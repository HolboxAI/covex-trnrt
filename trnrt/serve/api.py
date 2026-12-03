"""OpenAI-compatible HTTP server for one GLM-5.3-Flash engine.

- POST /v1/chat/completions: the prompt rendered by the model's chat template (the Hugging Face tokenizer's), the
  output's reasoning (`reasoning_content`) and tool calls (`tool_calls`) parsed out of it (serve/parsers.py), as one
  response or as server-sent events;
- POST /v1/completions: a prompt as text or token ids, through the same generation path;
- POST /v1/responses (serve/responses.py) and POST /v1/messages, /v1/messages/count_tokens (serve/anthropic.py): the
  OpenAI Responses and Anthropic Messages APIs, translated into the chat path;
- POST /tokenize and /detokenize (also under /v1);
- GET /v1/models;
- GET /health: 200 while the engine can serve, 503 with the reason once it cannot;
- GET /v1/stats: the KV-cache gauges the router (serve/router.py) uses to break ties between engines, the engine's live
  state, and request rates and latency percentiles over recent windows (serve/stats.py);
- GET /dashboard: a page drawing /v1/stats (serve/dashboard.py);
- GET /metrics: Prometheus counters and histograms (trnrt/metrics.py);
- The native API (serve/native.py): POST /generate, the info endpoints /model_info and /server_info, /get_load,
  /health_generate, /abort_request and /flush_cache.

In the benchmark mode (synthetic acceptance) every response carries the x-trnrt-synthetic-acceptance header and /health a
`benchmark_mode` block (serve/benchmark_mode.py).

A request may ask for `n` choices: each is its own engine request (Run), sharing the prompt through the prefix cache.

TRNRT_PROD_DIR keeps each finished request's record and the gauges on disk (serve/prodlog.py), and
TRNRT_PROMPT_CACHE_MB builds a chat turn's prompt ids from the previous turn's (serve/prompt_cache.py); both are off
unless set.

A request may carry a `session_id` (a string): the engine keeps that session's prefix referenced in its prefix cache,
and the router pins the session to one engine.

The engine is single-threaded and owned by one thread that runs the step loop (EngineLoop). HTTP handlers talk to it
only through a queue, and each request streams its tokens back through an asyncio queue. A client that disconnects
aborts its request, so the engine stops spending device time on output nobody will read.
"""

from __future__ import annotations

import asyncio
import atexit
import bisect
import contextlib
import copy
import dataclasses
import functools
import importlib
import json
import logging
import math
import os
import queue
import re
import signal
import sys
import threading
import time
import traceback
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from fastapi import FastAPI, HTTPException
from fastapi import Request as HTTPRequest
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse

from ..engine.request import Request, SamplingParams, Status
from ..engine.scheduler import QueueFull
from ..metrics import Metrics, kv_pages, spec_stats
from . import benchmark_mode
from .dashboard import PAGE as DASHBOARD_PAGE
from .parsers import (
    DEFAULT_REASONING_PARSER,
    REASONING_PARSERS,
    THINK_OPEN,
    StreamParser,
    chat_finish_reason,
    parse_full,
    serving_names,
    template_messages,
    tool_choice_error,
    tools_error,
)
from .prodlog import ProdLog
from .prompt_cache import PromptCache
from .stats import Stats
from .structured import grammar_spec

if TYPE_CHECKING:  # only annotations: importing this module does not load the engine and its model code
    from ..engine.engine import LLMEngine

logger = logging.getLogger(__name__)


@dataclass
class _Stream:
    """A request the engine runs: its tokens go to `out` on the event loop `loop`; `sent` of them so far."""

    req: Request
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue | _Tagged
    sent: int = 0
    metrics: bool = True  # counted in /metrics when it finishes (a /health_generate probe is not)
    stream: bool = False  # the HTTP response streams (GET /v1/stats's records)
    logs: bool = True  # its record goes to the production log (no_logs turns it off)
    at_arrival: tuple[int, int] | None = None  # (running, waiting) when the engine took it


@dataclass
class _Submit:
    """A request on its way to the engine thread. `out` receives, in order: ("accepted", Request), or ("error", why,
    HTTP status[, queue full]) if it was not accepted; then ("tokens", new ids, finish reason or None, their logprobs or
    None) until the finish reason is set, or ("error", why, HTTP status[, queue full]) if the engine fails or displaces
    it. The status is 400 for a request the engine refuses, 500 for an internal error that leaves the engine serving, and
    503 once the engine has failed or for a request a full queue refused or displaced (queue full: True, and the response
    carries QUEUE_FULL_HEADER so the router does not take the engine for failed). An aborted request (EngineLoop.abort,
    abort_all) ends with ("tokens", its undelivered ids, "abort", their logprobs)."""

    rid: str
    prompt_ids: list[int]
    params: SamplingParams
    loop: asyncio.AbstractEventLoop
    session_id: str | None = None
    priority: int | None = None
    out: asyncio.Queue | _Tagged = field(default_factory=asyncio.Queue)
    metrics: bool = True
    stream: bool = False
    logs: bool = True


# Set on a 503 that answers a full waiting queue (scheduler.QueueFull) or a request displaced from it: the engine is
# serving, unlike every other 503 it sends, so the router (serve/router.py) passes the answer on and keeps routing to it.
QUEUE_FULL_HEADER = "x-trnrt-queue-full"


class _Tagged:
    """One choice's view of a shared queue: each item put here arrives on `q` as (index, item). The engine thread only
    ever calls put_nowait on a request's queue (on its event loop), so the n requests of one HTTP request (`n` > 1) can
    share one queue and be read in arrival order."""

    def __init__(self, q: asyncio.Queue, index: int):
        self.q, self.index = q, index

    def put_nowait(self, item) -> None:
        self.q.put_nowait((self.index, item))


@dataclass
class _Flush:
    """A /flush_cache on its way to the engine thread, which answers `fut` with (flushed, message): at once when the
    engine is idle, else once it is idle, or with a refusal past `deadline` (time.monotonic())."""

    deadline: float
    loop: asyncio.AbstractEventLoop
    fut: asyncio.Future


def _resolve(fut: asyncio.Future, value) -> None:
    if not fut.done():  # its handler may have been cancelled (the client went away)
        fut.set_result(value)


# Engine loops of this process, held weakly: at exit each loop's thread stops after its step, then its engine closes
# (LLMEngine.close is idempotent), which stops its tensor-parallel workers.
_LOOPS: weakref.WeakSet = weakref.WeakSet()
# How long a loop's stop waits for the step in flight before the engine closes anyway (EngineLoop.stop). `serve` gives an
# engine this plus its tensor-parallel stop's bound to exit (__main__.ENGINE_STOP_S).
LOOP_STOP_WAIT_S = 120.0


@atexit.register
def _stop_loops() -> None:
    if DETOK_CHECK["checked"]:  # the streaming self-check's total (_Detok._check), for the engine log
        logger.info(
            "detok self-check at exit: %d streams checked, %d mismatches",
            DETOK_CHECK["checked"],
            DETOK_CHECK["mismatch"],
        )
    for lp in list(_LOOPS):
        lp.stop()
        lp.engine.close()


def serve(app: FastAPI, **kwargs) -> None:
    """uvicorn.run(app, **kwargs), with a SIGTERM that ends the process through SystemExit (status 143) once the server
    has shut down. After its graceful shutdown uvicorn restores the previous handler and raises the signal again
    (Server.capture_signals); under SIG_DFL that killed the process there, before the atexit hook that closes the
    engine, and the tensor-parallel workers then died in a broadcast instead of being told to exit."""
    import uvicorn

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    uvicorn.run(app, **kwargs)


class EngineLoop:
    """Owns the engine: one thread runs its step loop and is the only one that touches it. Handlers hand it requests
    and aborts through `inbox`; it hands each request's tokens to that request's asyncio queue after every step."""

    def __init__(self, engine: LLMEngine, name: str = "engine"):
        self.engine = engine
        # GET /v1/stats and /dashboard (serve/stats.py), and with TRNRT_PROD_DIR the production log (serve/prodlog.py),
        # under `name`, this engine's own directory. Fed on this loop's thread through _hook, which never raises.
        self.stats = Stats()
        self.stats.kv = lambda: kv_pages(engine)
        self.stats_errors = 0
        self._stats_err_t = float("-inf")
        self.prodlog = ProdLog.from_env(name, self.stats)
        if self.prodlog is not None:
            prodlog = self.prodlog
            self.stats.on_bucket = lambda g: prodlog.put("gauges", g)
        self._stopping = threading.Event()
        self.metrics = Metrics()
        self.vocab = engine.mcfg.vocab_size  # the embedding's rows: a prompt id outside them fails the step
        self.inbox: queue.Queue = queue.Queue()
        self.streams: dict[str, _Stream] = {}
        # Why the engine can no longer serve (a rank or this loop failed), None while it can: /health and every new
        # request answer 503 from then on. _gate orders setting it against queueing a request, so none goes unanswered.
        self.failed: str | None = None
        self._gate = threading.Lock()
        # The local-K counters for /metrics (_read_local_k): whether a step ran since they were last read, and whether
        # the engine has them at all (an engine without context-parallel row groups has none).
        self._local_k_stale = True
        self._local_k_none = False
        # time.monotonic() at the end of the last step that ran (/health_generate: a step that ends after a probe was
        # sent shows the engine is serving), and the /flush_cache waiting for the engine to be idle, if any.
        self.last_step = 0.0
        self._flush: _Flush | None = None
        self.thread = threading.Thread(target=self._run, name="trnrt-engine", daemon=True)
        self.thread.start()
        if engine.cfg.tp > 1:
            threading.Thread(target=self._watch_ranks, name="trnrt-rank-watch", daemon=True).start()
        _LOOPS.add(self)

    def stop(self, wait: float = LOOP_STOP_WAIT_S) -> None:
        """End the engine thread after its current step (at exit, before the engine closes), waiting at most `wait`
        seconds for that step. Idempotent."""
        self._stopping.set()
        self.inbox.put(("wake", None))
        # A failed loop's thread is gone, or blocked for good in a collective with a dead rank (_watch_ranks)
        if self.failed is None and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(wait)
            if self.thread.is_alive():
                logger.warning("trnrt: the engine thread did not stop within %.0f s; closing the engine anyway", wait)
        if self.prodlog is not None:
            self.prodlog.close()

    def health_error(self) -> str | None:
        """Why the engine cannot serve, or None. A worker that died while this loop waits in a step (a device collective
        with a dead peer) shows here before the loop can notice it."""
        if self.failed is not None:
            return self.failed
        dead = self.engine.dead_ranks()
        if dead:
            return f"tensor-parallel rank(s) {dead} exited"
        if not self.thread.is_alive() and not self._stopping.is_set():
            return "the engine thread exited"
        return None

    def _put(self, kind: str, payload) -> None:
        with self._gate:
            err = self.health_error()
            if err is not None:
                raise HTTPException(status_code=503, detail=f"engine failed: {err}")
            self.inbox.put((kind, payload))

    def submit(
        self,
        prompt_ids: list[int],
        params: SamplingParams,
        session_id: str | None = None,
        rid: str | None = None,
        metrics: bool = True,
        out: _Tagged | None = None,
        priority: int | None = None,
        stream: bool = False,
        logs: bool = True,
    ) -> _Submit:
        """Queue a request for the engine thread. `rid`: the client's request id, which /abort_request
        names; a new one when None. `metrics`: whether /metrics and /v1/stats count it. `out`: a choice's view of a
        shared queue (`n` > 1), instead of its own. `priority`: the per-request priority. `stream`: whether the HTTP
        response streams (GET /v1/stats's records). `logs`: whether its record goes to the production log (no_logs
        false turns it off)."""
        # Checked here, before the engine sees the request: an id outside the vocabulary fails the step, and at tp > 1
        # one failed step fails the engine for every request (_fail).
        if not prompt_ids or not all(type(t) is int and 0 <= t < self.vocab for t in prompt_ids):
            raise HTTPException(
                status_code=400, detail=f"prompt must be a non-empty list of token ids in [0, {self.vocab})"
            )
        if session_id is not None and not isinstance(session_id, str):
            raise HTTPException(status_code=400, detail="session_id must be a string")
        if rid is not None and not (isinstance(rid, str) and rid):
            raise HTTPException(status_code=400, detail="rid must be a non-empty string")
        sub = _Submit(
            rid or uuid.uuid4().hex,
            prompt_ids,
            params,
            asyncio.get_running_loop(),
            session_id,
            priority=priority,
            metrics=metrics,
            stream=stream,
            logs=logs,
        )
        if out is not None:
            sub.out = out
        self._put("add", sub)
        return sub

    def abort(self, rid: str, out: asyncio.Queue | _Tagged | None = None, finish: str | None = None) -> None:
        """Abort the request `rid`; with `out`, only while that submission still owns the rid (a refused submission
        with a rid already in use must not end the request that holds it). `finish`: the request ended here rather than
        in the engine (a stop_regex match, "stop"), so /metrics, /v1/stats and the production log record it as that
        finish, not as an abort."""
        self.inbox.put(("abort", (rid, out, finish)))

    def abort_all(self) -> None:
        """Abort every request the engine holds, and those queued for it before this call."""
        self.inbox.put(("abort_all", None))

    def flush(self, timeout_s: float) -> _Flush:
        """Ask the engine thread to drop its prefix cache (LLMEngine.flush_cache) once it is idle, waiting up to
        `timeout_s` for that (0 flushes only an engine idle when the request arrives)."""
        loop = asyncio.get_running_loop()
        f = _Flush(time.monotonic() + timeout_s, loop, loop.create_future())
        self._put("flush", f)
        return f

    def unflush(self, f: _Flush) -> None:
        """Withdraw flush `f` if the engine thread still waits to run it (its client went away): nobody asks for that
        flush any more, and while it waits every other /flush_cache is refused."""
        self.inbox.put(("unflush", f))

    def _hook(self, fn, *args) -> None:
        """Run a statistics or recording hook on the engine thread: an exception is counted and logged (at most once a
        minute), never raised, so recording cannot stop serving (GET /v1/stats shows the count as stats_errors)."""
        try:
            fn(*args)
        except Exception:  # the statistics must never fail a step or a request
            self.stats_errors += 1
            now = time.monotonic()
            if now - self._stats_err_t >= 60:
                self._stats_err_t = now
                logger.exception("trnrt: a statistics hook failed (%d so far)", self.stats_errors)

    def _tick(self, tokens: int) -> None:
        self._hook(self._tick_hook, tokens)

    def _tick_hook(self, tokens: int) -> None:
        s = getattr(self.engine, "scheduler", None)  # an engine stand-in may have none
        running, waiting = (len(s.running), len(s.waiting)) if s is not None else (0, 0)
        self.stats.tick(time.monotonic(), tokens, running, waiting)

    def _finished(self, st: _Stream, finish: str | None = None) -> None:
        """A request's end: its record into the live statistics and the production log (O(1), never blocks). None for
        a request submitted with metrics=False (a /health_generate probe), however it ends: finished or aborted."""
        if st.metrics:
            self._hook(self._finished_hook, st, finish)

    def _failed(self, kind: str, metrics: bool) -> None:
        """A request that never ran or that a failure ended, counted in /v1/stats unless submitted with metrics=False."""
        if metrics:
            self._hook(self.stats.failed, kind)

    def _finished_hook(self, st: _Stream, finish: str | None) -> None:
        rec = self.stats.record(st.req, st.stream, st.at_arrival, finish)
        if self.prodlog is not None and st.logs:
            self.prodlog.put("requests", rec)

    def _drain(self, block: bool) -> None:
        try:
            item = self.inbox.get(timeout=0.05) if block else self.inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            kind, payload = item
            if kind == "add":
                self._add(payload)
            elif kind == "abort":
                rid, out, finish = payload
                st = self.streams.get(rid)
                if st is not None and (out is None or st.out is out):
                    del self.streams[rid]
                    self._abort(st)
                    if finish is not None and st.metrics:  # ended by the host: counted as it finished, at this moment
                        self.metrics.on_finish(st.req, finish, time.monotonic())
                    self._finished(st, finish or "abort")
            elif kind == "abort_all":
                streams, self.streams = self.streams, {}
                for st in streams.values():
                    self._abort(st)
                    self._finished(st, "abort")
            elif kind == "flush":
                self._start_flush(payload)
            elif kind == "unflush" and self._flush is payload:  # not run yet: one done or refused is gone from here
                self._flush = None
                logger.info("trnrt: a pending flush_cache was withdrawn: its client went away")
            # "wake": nothing to do, the loop re-checks whether it is stopping
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                return

    def _add(self, sub: _Submit) -> None:
        post = sub.loop.call_soon_threadsafe
        if sub.rid in self.streams:  # a client's rid (on /generate) names one request at a time
            post(sub.out.put_nowait, ("error", f"rid {sub.rid!r} is already in use", 400))
            return
        # priority only when sent: an engine without priority scheduling refuses any value (LLMEngine.add_request)
        extra = {} if sub.priority is None else {"priority": sub.priority}
        sch = getattr(self.engine, "scheduler", None)
        at_arrival = (len(sch.running), len(sch.waiting)) if sch is not None else None
        try:
            req = self.engine.add_request(sub.prompt_ids, sub.params, rid=sub.rid, session_id=sub.session_id, **extra)
        except QueueFull as e:
            post(sub.out.put_nowait, ("error", str(e), 503, True))
            self._failed("queue_full", sub.metrics)
        except ValueError as e:
            post(sub.out.put_nowait, ("error", str(e), 400))
            self._failed("refused", sub.metrics)
        except Exception as e:  # noqa: BLE001  add_request raised before the request reached the scheduler
            traceback.print_exc()  # (its last step): that request fails, the engine keeps serving
            post(sub.out.put_nowait, ("error", f"request refused: {e!r}", 500))
            self._failed("error", sub.metrics)
        else:
            self.streams[sub.rid] = _Stream(
                req, sub.loop, sub.out, metrics=sub.metrics, stream=sub.stream, at_arrival=at_arrival, logs=sub.logs
            )
            post(sub.out.put_nowait, ("accepted", req))

    def _abort(self, st: _Stream) -> None:
        """Abort a request taken out of `streams`. Its handler, if still listening (an /abort_request; a disconnected
        client's is gone), gets the tokens not yet delivered and the finish reason "abort"."""
        req = st.req
        if req.status is not Status.FINISHED:
            self.engine.abort(req)
        out = req.output_ids
        with_lp = req.params.logprobs is not None
        ready = min(len(out), len(req.logprobs)) if with_lp else len(out)
        new = out[st.sent : ready]
        lps = req.logprobs[st.sent : ready] if with_lp else None
        st.loop.call_soon_threadsafe(st.out.put_nowait, ("tokens", new, "abort", lps))

    def _start_flush(self, f: _Flush) -> None:
        """A /flush_cache, in inbox order: done now if the engine is idle, refused if another is waiting or the request
        set no time to wait, else kept until the engine is idle or its deadline passes (_check_flush)."""
        if self._flush is not None:
            f.loop.call_soon_threadsafe(_resolve, f.fut, (False, "Another flush_cache is already in progress."))
            return
        self._flush = f
        self._check_flush()

    def _check_flush(self) -> None:
        f = self._flush
        if f is None:
            return
        if not self.engine.has_work():
            self._flush = None
            try:
                self.engine.flush_cache()
            except Exception as e:  # noqa: BLE001  a failed flush is the request's answer, never the engine's end
                traceback.print_exc()
                result = (False, f"flush_cache failed: {e!r}")
            else:
                logger.info("trnrt: prefix cache flushed")
                result = (True, "")
            f.loop.call_soon_threadsafe(_resolve, f.fut, result)
        elif time.monotonic() >= f.deadline:
            self._flush = None
            busy = len(self.engine.scheduler.running) + len(self.engine.scheduler.waiting)
            f.loop.call_soon_threadsafe(
                _resolve, f.fut, (False, f"Cache not flushed: {busy} requests are running or waiting.")
            )

    def _run(self) -> None:
        try:
            self._loop()
        except BaseException as e:  # noqa: BLE001  outside a step (a step's own failure is _loop's): nothing would serve requests
            traceback.print_exc()
            self._fail(f"the engine loop failed: {e!r}")

    def _watch_ranks(self) -> None:
        """A rank that dies while the loop waits in a step leaves no thread to notice it: a collective with a dead peer
        can block instead of raising (gloo on macOS does until its timeout; a device collective too). This thread is the
        only check: the loop does not poll its workers between steps (each poll's waitpid calls release the GIL early in
        the step's gap, and the engine thread then waits behind the streams' detokenize). So it polls every 0.25 s and
        fails at first sight: a dead rank does not come back."""
        while not self._stopping.wait(0.25) and self.failed is None:
            dead = self.engine.dead_ranks()
            if dead:
                self._fail(f"tensor-parallel rank(s) {dead} exited")
                return

    def _read_local_k(self) -> None:
        """While the engine is idle (no step in flight, so the read waits for nothing): the local-K selection's counters
        for /metrics (metrics.local_k_lines), read here because this thread alone touches the engine, and only when a
        render asked for them and a step ran since the last read. An engine without them is asked once."""
        if self._local_k_none or not self._local_k_stale or not self.metrics.local_k_wanted:
            return
        self._local_k_stale = False
        read = getattr(self.engine, "local_k_counts", None)
        try:
            counts = read() if read is not None else None
        except Exception:  # noqa: BLE001  a counter, never a reason to stop serving
            traceback.print_exc()
            return
        self._local_k_none = counts is None
        self.metrics.set_local_k(counts)

    def _fail(self, reason: str) -> None:
        """A rank or this loop failed: every open and queued request gets the error, and the engine stops its workers
        without another word to them (LLMEngine.close_failed): a broadcast to a dead peer raises, and one to a live peer
        waits behind a step that will never finish. Requests are not aborted for the same reason: an abort releases the
        request's cached state, which can broadcast to the workers. The first caller wins (this loop's thread or
        _watch_ranks)."""
        with self._gate:
            if self.failed is not None:
                return
            self.failed = reason
        logger.error("trnrt: %s; /health answers 503 and the engine shuts down", reason)
        streams, self.streams = self.streams, {}
        for st in streams.values():
            st.loop.call_soon_threadsafe(st.out.put_nowait, ("error", f"engine failed: {reason}", 503))
            self._failed("engine", st.metrics)
        flushes = [self._flush] if self._flush is not None else []
        self._flush = None
        while True:
            try:
                kind, payload = self.inbox.get_nowait()
            except queue.Empty:
                break
            if kind == "add":
                payload.loop.call_soon_threadsafe(payload.out.put_nowait, ("error", f"engine failed: {reason}", 503))
            elif kind == "flush":
                flushes.append(payload)
        for f in flushes:
            f.loop.call_soon_threadsafe(_resolve, f.fut, (False, f"engine failed: {reason}"))
        try:
            self.engine.close_failed()
        except Exception:  # noqa: BLE001  the requests are answered; a teardown error must not hide the reason
            traceback.print_exc()

    def _loop(self) -> None:
        while not self._stopping.is_set() and self.failed is None:
            self._drain(block=not self.engine.has_work())
            self._check_flush()
            if not self.engine.has_work():
                self._read_local_k()
                self._tick(0)
                continue
            self._local_k_stale = True
            try:
                self.engine.step()
            except Exception as e:  # noqa: BLE001  never let the engine thread die silently
                traceback.print_exc()
                if self.engine.cfg.tp > 1:  # rank 0 left a step its workers ran or wait in: the ranks are out of step
                    dead = self.engine.dead_ranks()
                    gone = f"; tensor-parallel rank(s) {dead} exited" if dead else ""
                    self._fail(f"engine step failed: {e!r}{gone}")
                    return
                for st in self.streams.values():
                    st.loop.call_soon_threadsafe(st.out.put_nowait, ("error", f"engine step failed: {e}", 500))
                    if st.req.status is not Status.FINISHED:
                        self.engine.abort(st.req)
                    self._failed("engine", st.metrics)
                self.streams.clear()
                continue
            self.last_step = time.monotonic()
            handed = 0  # output tokens handed out by this step (GET /v1/stats: the aggregate output tok/s)
            batch: dict = {}  # one cross-thread call per event loop and step, not one per stream
            for rid, st in list(self.streams.items()):
                req = st.req
                out = req.output_ids
                finished = req.status is Status.FINISHED
                with_lp = req.params.logprobs is not None
                # With logprobs on, only the tokens whose logprobs are recorded go out, so every token carries its own.
                ready = len(out) if finished or not with_lp else min(len(out), len(req.logprobs))
                if finished and req.error is not None:  # ended unserved: displaced from a full queue
                    batch.setdefault(st.loop, []).append((st.out, ("error", req.error[1], req.error[0], True)))
                    del self.streams[rid]
                    self._failed("displaced", st.metrics)
                    continue
                if ready > st.sent or finished:
                    new = out[st.sent : ready]
                    handed += len(new)
                    lps = req.logprobs[st.sent : ready] if with_lp else None
                    st.sent = ready
                    batch.setdefault(st.loop, []).append(
                        (st.out, ("tokens", new, req.finish_reason if finished else None, lps))
                    )
                if finished:
                    del self.streams[rid]
                    if st.metrics:  # a /health_generate probe is counted in neither /metrics nor /v1/stats
                        self.metrics.on_finish(req)
                    self._finished(st)
            for loop, items in batch.items():
                loop.call_soon_threadsafe(_deliver, items)
            self._tick(handed)


def _deliver(items) -> None:
    for q, item in items:
        q.put_nowait(item)


# The streaming self-check: every stream checks, when it ends, that what it streamed is a prefix of the full decode of its
# ids, and all of it when no stop string cut it. Counted here, one warning logged per mismatch, the total at exit.
DETOK_CHECK = {"checked": 0, "mismatch": 0}


class _Detok:
    """A streamed request's text, pushed a few tokens at a time. Not an incremental detokenizer: each push decodes
    every token id received so far, from the first, and returns the text past what it returned before, so the decoding
    work of a request grows with the square of its length.

    Never emits half of a multi-byte character, and with stop strings it holds back the
    last `max(len(stop)) - 1` characters until they cannot start a stop string, so a stop
    sequence is never partially streamed. Output is cut before the first stop string, as
    the OpenAI API specifies, or after it with `keep` (include_stop_str_in_output, no_stop_trim).

    `regexes` are the stop_regex patterns, as (compiled, the longest text a match can span or None): the output
    ends at the end of the first match, the matched text included. A match starts at most STOP_REGEX_SPAN characters
    before the text already searched. A match never takes back text already streamed. `matched`: the stop string or
    pattern that ended the output, None until one does.

    `protect` is the request's min_tokens: a stop string or pattern counts only once the output has more tokens than that,
    and only if it ends past the text of the first `protect` tokens, as the engine checks it (engine._stop_in). One
    that ends among them stays in the text.
    """

    def __init__(
        self,
        tokenizer,
        stops: tuple[str, ...] = (),
        incremental: bool = False,
        rid: str = "",
        regexes: tuple[tuple[re.Pattern, int | None], ...] = (),
        keep: bool = False,
        skip_special: bool = True,
        protect: int = 0,
    ):
        self.tok = tokenizer
        self.protect = protect
        self._head: int | None = None  # the length of the protected tokens' text, once the output is past them
        self.rid = rid
        self.stops = stops
        self.keep = keep
        # With keep the text up to a stop string's end is emitted either way, so nothing needs holding back.
        self.hold = 0 if keep else max((len(x) for x in stops), default=1) - 1
        self.regexes = regexes
        self.skip_special = skip_special
        self.matched: str | None = None
        self._searched = 0  # how much of the text the regexes have been searched over
        self.ids: list[int] = []
        self.emitted = 0
        self.stopped = False
        # incremental (the server's streams): the text so far is kept and extended by decoding a window of the newest ids
        # (from the last point where the text was complete, TGI's prefix / read offsets), instead of decoding every id on
        # every push, which is O(n^2) per stream and holds the GIL while the engine thread waits. The final push decodes
        # the whole output once, so the complete text is the full decode. incremental=False (decode it all, every push) is
        # the reference the tests compare against.
        self.incremental = incremental
        self._text = ""
        self._po = self._ro = 0
        self._streamed: list[str] | None = [] if incremental else None  # the self-check's record (DETOK_CHECK)

    def _check(self, full: str | None) -> None:
        """DETOK_CHECK: everything this stream emitted is a prefix of the full decode of its ids, and all of it if the
        stream ended without a stop string. `full`: that decode when the caller has it (the final push), else decoded
        here."""
        if full is None:
            full = self.tok.decode(self.ids, skip_special_tokens=self.skip_special)
        got = "".join(self._streamed or ())  # set for an incremental stream, the only caller (push)
        DETOK_CHECK["checked"] += 1
        if full.startswith(got) and (self.stopped or got == full):
            return
        DETOK_CHECK["mismatch"] += 1
        i = next((k for k, (a, b) in enumerate(zip(got, full)) if a != b), min(len(got), len(full)))
        logger.warning(
            "detok self-check mismatch %d of %d: rid %s, streamed %d chars, the full decode %d, first difference at "
            "offset %d",
            DETOK_CHECK["mismatch"],
            DETOK_CHECK["checked"],
            self.rid,
            len(got),
            len(full),
            i,
        )

    def _decoded(self, final: bool) -> str:
        skip = self.skip_special
        if final or not self.incremental:
            return self.tok.decode(self.ids, skip_special_tokens=skip)
        prefix = self.tok.decode(self.ids[self._po : self._ro], skip_special_tokens=skip)
        new = self.tok.decode(self.ids[self._po :], skip_special_tokens=skip)
        if new.startswith(prefix) and len(new) > len(prefix) and not new.endswith("\ufffd"):
            self._text += new[len(prefix) :]
            self._po, self._ro = self._ro, len(self.ids)
            return self._text
        # Not committed (the newest character is incomplete, or the window added no text): the text as the full decode
        # reads it now, the incomplete character's U+FFFD included, so a stop string before that character is found at
        # this push, as the full decode finds it (returning only the committed text + U+FFFD finds it one push late).
        # The offsets stay, so the next push re-decodes the window from the same complete point.
        if new.startswith(prefix):
            return self._text + new[len(prefix) :]
        return self._text + "\ufffd"  # an incomplete character: held back below, as the full decode's would be

    def _stop_at(self, text: str, final: bool) -> int | None:
        """Where the output ends, if a stop string or a stop regex is in `text`: the earliest to start wins (a stop
        string on a tie). Sets `matched`."""
        if self.protect and self._head is None:
            if len(self.ids) <= self.protect:  # every token so far is protected (min_tokens)
                if self.regexes:
                    self._searched = len(text if final else text.rstrip("\ufffd"))
                return None
            self._head = len(self.tok.decode(self.ids[: self.protect], skip_special_tokens=self.skip_special))
        head = self._head or 0  # a match must end past this
        best: tuple[int, int, str] | None = None  # (start, end of the output, what matched)
        for x in self.stops:
            i = text.find(x, max(0, head - len(x) + 1))
            if i >= 0 and (best is None or i < best[0]):
                best = (i, i + len(x) if self.keep else i, x)
        if self.regexes:
            # An incomplete character's U+FFFD is not text yet: a pattern must not match it.
            body = text if final else text.rstrip("\ufffd")
            for rx, width in self.regexes:
                # Only a match that ends in the new text is new, and a bounded one starts at most `width` before it;
                # none is looked for more than STOP_REGEX_SPAN characters back (the search's cost, see there).
                # Searching from a position (not a slice) keeps anchors and lookbehinds reading the whole text.
                span = STOP_REGEX_SPAN if width is None else min(width, STOP_REGEX_SPAN)
                start = max(0, self._searched - span - 8)
                m = rx.search(body, start)
                while self.protect and m is not None and m.end() <= head:  # ends among the protected tokens
                    # Look past it. A search position past the end is clamped to the end, where a zero-width match
                    # would repeat forever: nothing is left to search.
                    m = rx.search(body, m.start() + 1) if m.start() < len(body) else None
                if m is not None and (best is None or m.start() < best[0]):
                    best = (m.start(), m.end(), rx.pattern)
            self._searched = len(body)
        if best is None:
            return None
        self.matched = best[2]
        return max(best[1], self.emitted)

    def push(self, ids: list[int], final: bool, drop_last: bool = False) -> str:
        """The text these ids add. drop_last: the last id is the stop token that ended the request (EOS or a
        stop_token_ids entry), which is not part of the text (it is left out)."""
        if self.stopped:
            return ""
        self.ids.extend(ids)
        if drop_last and ids:
            self.ids.pop()
        text = self._decoded(final)
        cut = self._stop_at(text, final)
        if cut is not None:
            self.stopped = True
            end = cut
        elif final:
            end = len(text)
        else:
            if text.endswith("\ufffd"):  # an incomplete multi-byte character
                return ""
            end = max(self.emitted, len(text) - self.hold)
        delta = text[self.emitted : end]
        self.emitted = end
        if self._streamed is not None:
            self._streamed.append(delta)
            if final or self.stopped:
                self._check(text if final else None)  # the final push's text is already the full decode
        return delta


# Request fields that would change the output in a way no served graph computes (prompt logprobs, logit biases, an
# echoed or suffixed prompt, min_new_tokens on the OpenAI endpoints): refused with a 400, never ignored. Each is
# accepted at its neutral values, absent or listed here, which OpenAI SDKs and agent harnesses send by default. Guided
# decoding (serve/structured.py), min_tokens, penalties and a thinking budget go to the engine, which refuses them unless
# it was started with the graphs that serve them (engine/request.py unsupported).
_NEUTRAL: dict[str, tuple[object, ...]] = {
    "prompt_logprobs": (None,),
    "logit_bias": (None, {}),
    "echo": (None, False),
    "suffix": (None, ""),
    "min_new_tokens": (None, 0),
    "add_generation_prompt": (None, True),
    "continue_final_message": (None, False),
    # A slow tokenizer's decode option; the fast tokenizer the server decodes with has no such switch.
    "spaces_between_special_tokens": (None, True),
    "functions": (None, []),
    "function_call": (None, "none", "auto"),
    # One tier of service: "flex" and "priority" would promise a latency or price class this server does not have.
    "service_tier": (None, "auto", "default"),
    # Nothing is kept for a later retrieval, so a request asking for that is refused, as /v1/responses refuses it.
    "store": (None, False),
    # The output's modalities: text is what this server returns, so only text is served.
    "modalities": (None, ["text"]),
}


def _stream_flags(body: dict) -> tuple[bool, bool]:
    """stream, and stream_options.include_usage."""
    opts = body.get("stream_options") or {}
    return _flag(body, "stream"), isinstance(opts, dict) and _flag(opts, "include_usage")


# Every top-level field /v1/chat/completions and /v1/completions know: read (_params, chat_prompt, _stop_rules,
# structured.grammar_spec, Run), refused unless neutral (_NEUTRAL), or accepted and ignored because it never changes the
# output: `model` (one model is served), `user`, `safety_identifier`, `metadata`, and `prompt_cache_key` and
# `prompt_cache_retention` (OpenAI bookkeeping and prompt-cache hints that SDKs and agent harnesses send; the prefix
# cache here matches every prompt by its tokens). Any other field is refused with a 400 naming it, never ignored
# (invariant 7): an unknown one (`prediction`, `audio`, a typo such as `max_token`) used to be answered 200 as if it had
# been applied. Sent as null it is unset, as every field is, and accepted: SDKs send null for an argument passed as
# None. A field read here must be added here, or every request using it is refused (tests/test_serve_api.py sends each).
_IGNORED = frozenset({"model", "user", "safety_identifier", "metadata", "prompt_cache_key", "prompt_cache_retention"})
_READ = frozenset(
    {
        "session_id", "stream", "stream_options", "priority",
        "max_tokens", "max_completion_tokens", "n", "best_of",
        "temperature", "top_p", "top_k", "min_p", "seed", "ignore_eos", "logprobs",
        "repetition_penalty", "frequency_penalty", "presence_penalty", "min_tokens", "thinking_token_budget",
        "stop", "stop_token_ids", "stop_regex", "include_stop_str_in_output", "no_stop_trim", "skip_special_tokens",
        "response_format", "structured_outputs", "guided_json", "guided_regex", "guided_choice", "guided_grammar",
        "json_schema", "regex", "ebnf",
    }
)  # fmt: skip
# Read by one endpoint only: the other would ignore them.
_CHAT_ONLY = frozenset(
    {
        "messages",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "chat_template_kwargs",
        "reasoning_effort",
        "top_logprobs",
    }
)
_COMPLETION_ONLY = frozenset({"prompt"})
# The neutral fields (_NEUTRAL) of one endpoint: the other refuses them like any field it does not know.
_NEUTRAL_CHAT_ONLY = frozenset(
    {"functions", "function_call", "add_generation_prompt", "continue_final_message", "modalities"}
)
_NEUTRAL_COMPLETION_ONLY = frozenset({"echo", "suffix"})
_KNOWN = {
    True: _IGNORED | _READ | (_NEUTRAL.keys() - _NEUTRAL_COMPLETION_ONLY) | _CHAT_ONLY,
    False: _IGNORED | _READ | (_NEUTRAL.keys() - _NEUTRAL_CHAT_ONLY) | _COMPLETION_ONLY,
}


def _refuse_unknown(body: dict, chat: bool) -> None:
    """400 naming every top-level field this endpoint does not know (_KNOWN), before anything is rendered or queued. A
    field sent as null is unset, as everywhere else, so it is not refused."""
    unknown = sorted(k for k, v in body.items() if v is not None and k not in _KNOWN[chat])
    if unknown:
        raise _bad(
            f"unknown field{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}: not supported by this endpoint, "
            "which refuses a field rather than ignore it; send the request without it"
        )


def _neutral(v: object, neutral: tuple[object, ...]) -> bool:
    """Whether v is one of the neutral values, with a boolean never equal to a number: 0 == False in Python, and
    `store: 0` is not `store: false`. Numbers still match across int and float (`min_new_tokens: 0.0` is 0), as _int
    takes an integral float."""

    def num(x: object) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    return any((type(v) is type(n) or (num(v) and num(n))) and v == n for n in neutral)


def _refused(body: dict) -> list[str]:
    return [k for k, neutral in _NEUTRAL.items() if not _neutral(body.get(k), neutral)]


_INT64_MAX = 2**63 - 1


def _bad(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def _error(detail: str, status: int, queue_full: bool = False) -> HTTPException:
    """The HTTP error of an engine's ("error", detail, status[, queue_full]) (_Submit): a full queue's 503 carries
    QUEUE_FULL_HEADER."""
    return HTTPException(status_code=status, detail=detail, headers={QUEUE_FULL_HEADER: "1"} if queue_full else None)


def _int(body: dict, key: str, default, lo: int, hi: int = _INT64_MAX):
    """body[key] as an int in [lo, hi] (a float with no fraction counts), or `default` when it is absent or null. 400
    otherwise: a value the engine would only fail on in a step must not get there (numpy refuses a negative or
    fractional seed, and the sampling inputs are int64 arrays), since at tp > 1 one failed step fails the engine for
    every request (EngineLoop._fail)."""
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if type(v) is not int or not lo <= v <= hi:
        raise _bad(f"{key} must be an integer in [{lo}, {hi}]")
    return v


def _num(
    body: dict, key: str, default: float, lo: float = -math.inf, hi: float = math.inf, lo_open: bool = False
) -> float:
    """body[key] as a finite number in [lo, hi] ((lo, hi] with lo_open), or `default` when it is absent or null (null
    is the OpenAI SDKs' way to leave a field unset). 400 otherwise: a NaN temperature reaches the device's top-k."""
    v = body.get(key)
    if v is None:
        return default
    try:
        ok = type(v) in (int, float) and math.isfinite(v) and (lo < v if lo_open else lo <= v) and v <= hi
    except OverflowError:  # an int too large for a float
        ok = False
    if not ok:
        raise _bad(f"{key} must be a number in {'(' if lo_open else '['}{lo}, {hi}]")
    return float(v)


def _flag(body: dict, key: str, default: bool = False) -> bool:
    v = body.get(key)
    if v is None:
        return default
    if not isinstance(v, bool):
        raise _bad(f"{key} must be true or false")
    return v


# The sampling fields a checkpoint's generation_config.json may set defaults for, with the range each must be in.
# Penalties are left out: a default the engine refuses (engine.unsupported) would fail every request.
_GEN_DEFAULTS = {"temperature": (0.0, math.inf), "top_p": (0.0, 1.0), "top_k": (-1, _INT64_MAX), "min_p": (0.0, 1.0)}


def generation_defaults(model_path: str | None) -> dict[str, float]:
    """The checkpoint's sampling defaults, from its generation_config.json, for a request that sets none.
    GLM-5.3-Flash's (eb9eb208) sets temperature 1.0 and top_p 0.95, so a
    request without top_p sampled the whole candidate set at top_p 1.0. A value of the wrong type or out of range is
    left out (the server's own default stands) and logged; no file, no defaults. Its max_new_tokens, a positive
    integer, comes back too: the most a request that sets no token limit may generate (_params)."""
    if not model_path:
        return {}
    path = os.path.join(model_path, "generation_config.json")
    try:
        with open(path) as f:
            gen = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        logger.warning("trnrt: %s is unreadable (%s); no sampling defaults from it", path, e)
        return {}
    out: dict[str, float] = {}
    for k, (lo, hi) in _GEN_DEFAULTS.items():
        v = gen.get(k) if isinstance(gen, dict) else None
        if v is None:
            continue
        if type(v) in (int, float) and math.isfinite(v) and lo <= v <= hi and (k != "top_p" or v > 0):
            out[k] = v
        else:
            logger.warning("trnrt: %s sets %s to %r, out of range; not used as a default", path, k, v)
    max_new = gen.get("max_new_tokens") if isinstance(gen, dict) else None
    if type(max_new) is int and max_new >= 1:
        out["max_new_tokens"] = max_new
    elif max_new is not None:
        logger.warning("trnrt: %s sets max_new_tokens to %r, not a positive integer; not used", path, max_new)
    return out


def _params(
    body: dict, default_max: int, chat: bool, vocab: int, defaults: dict[str, float] | None = None
) -> SamplingParams:
    """A request's sampling. Every field is checked here, before the request is queued: 400 for a value of the wrong
    type or out of range, and the default for a null. default_max is used when the request sets no max_tokens;
    `defaults` (generation_defaults) replace the server's own temperature, top_p, top_k and min_p defaults, and their
    max_new_tokens caps default_max. A request's own max_tokens or max_completion_tokens is not capped."""
    d = defaults or {}
    asked = _refused(body)
    if asked:
        raise _bad(f"not supported: {', '.join(asked)}")
    stop = body.get("stop")
    stop = () if stop is None else (stop,) if isinstance(stop, str) else stop
    if not (isinstance(stop, (list, tuple)) and all(isinstance(x, str) and x for x in stop)):
        raise _bad("stop must be a non-empty string or a list of them")
    stop_ids = body.get("stop_token_ids") or ()
    if not (isinstance(stop_ids, (list, tuple)) and all(type(t) is int and 0 <= t < vocab for t in stop_ids)):
        raise _bad(f"stop_token_ids must be a list of token ids in [0, {vocab})")
    if chat:  # chat: `logprobs` turns them on, `top_logprobs` asks for alternatives
        top = _int(body, "top_logprobs", 0, 0, 20)  # the device returns at most 20 alternatives per token
        if top and not _flag(body, "logprobs"):
            raise _bad("top_logprobs needs logprobs set to true")
        logprobs = top if _flag(body, "logprobs") else None
    else:  # completions: `logprobs` is the number of alternatives (false: none, as absent)
        logprobs = None if body.get("logprobs") is False else _int(body, "logprobs", None, 0, 20)
    max_new = _int(body, "max_tokens", None, 1)
    if max_new is None:
        default_max = min(default_max, int(d.get("max_new_tokens", default_max)))
        max_new = _int(body, "max_completion_tokens", default_max, 1)
    min_tokens = _int(body, "min_tokens", 0, 0)
    if min_tokens > max_new:
        raise _bad(f"min_tokens ({min_tokens}) must be at most max_tokens ({max_new})")
    try:
        grammar = grammar_spec(body)
    except ValueError as e:
        raise _bad(str(e)) from None
    top_k = _int(body, "top_k", int(d.get("top_k", 0)), -1)  # -1 and 0 both turn it off
    return SamplingParams(
        max_new_tokens=max_new,
        temperature=_num(body, "temperature", d.get("temperature", 1.0), lo=0.0),
        top_p=_num(body, "top_p", d.get("top_p", 1.0), lo=0.0, hi=1.0, lo_open=True),
        top_k=max(top_k, 0),
        min_p=_num(body, "min_p", d.get("min_p", 0.0), lo=0.0, hi=1.0),
        repetition_penalty=_num(body, "repetition_penalty", 1.0, lo=0.0, lo_open=True),
        frequency_penalty=_num(body, "frequency_penalty", 0.0),
        presence_penalty=_num(body, "presence_penalty", 0.0),
        logprobs=logprobs,
        thinking_token_budget=_int(body, "thinking_token_budget", None, 0),
        grammar=grammar,
        min_tokens=min_tokens,
        stop=tuple(stop),
        stop_token_ids=tuple(stop_ids),
        ignore_eos=_flag(body, "ignore_eos"),
        seed=_int(body, "seed", None, 0),
    )


# `n` choices per request at most: each is its own engine request, holding a decode seat.
MAX_N = 128
# stop_regex: patterns per request, and characters per pattern, at most. Each pattern is searched on the event loop at
# every streamed piece of text, over the new text and the longest span a match can have, at most STOP_REGEX_SPAN
# characters before it. CPython's re holds the GIL through a search and cannot be stopped, so its cost is bounded before
# it runs. The span bounds the text, and _search_cost bounds the time over it: it refuses the shapes whose search time
# grows faster than the square of the text's length, and it prices the rest in units of one plain repeat's search
# (`\w+@` over a run of letters), whose time does grow with that square. A pattern may cost MAX_STOP_REGEX_COST, a
# request MAX_STOP_REGEX_REQUEST_COST: its patterns' costs times its `n`, as each choice searches every pattern at each
# of its streamed pieces. Measured over 2048 characters (CPython 3.13, one Apple M3 Max core; across runs): the unit,
# `\w+@` over a run of `a`, 13 to 21 ms a search; `(?:a|a)(?:a|a)(?:a|a)(?:a|a)\w+@` (16 ways to match before a
# repeat, cost 16, the cap) 0.21 to 0.34 s over a run of `a`; so a request at its cap, about twice that at every
# streamed piece. A search is slowest on a text its pattern matches a long way into, such as a long run of one letter.
# The matches are those of a search over the whole output but for one that starts more than the span before the newest
# text, which a stop pattern's match rarely does.
MAX_STOP_REGEX = 16
MAX_STOP_REGEX_CHARS = 1024
MAX_STOP_REGEX_COST = 16
MAX_STOP_REGEX_REQUEST_COST = 32
STOP_REGEX_SPAN = 2048


@dataclass(frozen=True)
class StopRules:
    """A request's host-side stop rules (the engine matches stop strings and stop tokens itself): stop_regex as
    (compiled, the longest text a match spans or None); keep: the stop text stays in the output
    (include_stop_str_in_output, no_stop_trim); skip_special: skip_special_tokens."""

    regexes: tuple[tuple[re.Pattern, int | None], ...] = ()
    keep: bool = False
    skip_special: bool = True


def _match_width(pattern: str) -> int | None:
    """The longest text a match of `pattern` can span, None if unbounded (or unknown): the window a new match can start
    in. Read from the regex parser's own width."""
    try:
        parser = importlib.import_module("re._parser")
        hi = parser.parse(pattern).getwidth()[1]
    except Exception:  # noqa: BLE001  a private module: without it every pattern is searched over the whole text
        return None
    return int(hi) if hi < 1 << 20 else None


# The characters two character sets are compared on (_backtracking): Latin, the common spaces and line separators, and a
# digit, letter and symbol from other scripts, plus every literal and range end of the pattern itself.
_STOP_REGEX_PROBES = [chr(c) for c in range(0x300)] + list("\u00a0\u2028\u3000\u0663\u4e2d\u0416\U0001f642")
_STOP_REGEX_CATEGORY = {
    "DIGIT": re.compile(r"\d"),
    "NOT_DIGIT": re.compile(r"\D"),
    "SPACE": re.compile(r"\s"),
    "NOT_SPACE": re.compile(r"\S"),
    "WORD": re.compile(r"\w"),
    "NOT_WORD": re.compile(r"\W"),
    "LINEBREAK": re.compile("\n"),
    "NOT_LINEBREAK": re.compile("[^\n]"),
}


class _Backtracking(Exception):
    pass


def _backtracking(pattern: str) -> str | None:
    """Why stop_regex refuses `pattern` (_search_cost), or None."""
    return _search_cost(pattern)[0]


def _search_cost(pattern: str) -> tuple[str | None, int]:
    """Why Python's backtracking matcher could take more than quadratic time on some text to search `pattern`, or too
    long a quadratic time, or None; and the pattern's cost, a bound on its search's time in units of one plain repeat's
    (`\\w+@` over a run of letters). stop_regex refuses what this names (a linear-time engine would be a new dependency,
    and CPython's re holds the GIL through a search, so a worker thread or a timeout cannot bound one). Three shapes
    grow faster than the square of the text's length:
    - a repeat that can iterate more than once over a part that can match more than one way (a variable length or an
      alternation): `(a+)+b`, `(a|a)*b`, `(a{1,3}){1,10}b`, exponential in the text's length;
    - two repeats in a row that can take the same characters (nothing they cannot both match between them): `a*a*b`,
      `\\d+\\s*\\d+`, `.*x.*y`, a power of the length per repeat. A possessive repeat or an atomic group after a repeat
      counts too (`.+.*+x`, `.+(?>.*)x`): it gives nothing back itself, but the repeat before it runs it again at every
      character it gives back;
    - a lookaround whose part can match more than one way or texts of different lengths: `(?=.*x)`, `(?!a|ab)`. The
      matcher runs a lookaround again at every position a repeat around it tries, so `[^~]+(?=[^~]*~~)~` and
      `(?:.(?!.*@@))+@@` are cubic. A lookaround of one width that matches one way (`foo(?!bar)`) is served.
    The rest grows with the square of the length, times the cost: the ways to match, which alternations whose branches
    can start alike multiply (`(?:Answer|Ans)` 2, `(?:.|.)` 2), as an optional part that can match the empty text itself
    does (`(?:b?)?` 2), times one plus the longest walk, the steps the matcher takes again at every character a repeat
    gives back: the part after the repeat that the repeat could also take (`.*` then 15 characters, 15) and a
    lookaround's part, after a repeat or inside one. Past MAX_STOP_REGEX_COST the pattern is refused too: `.+` then a
    thousand `.`, or `(?:.(?!.{30}@))+@`, takes about a second over 2048 characters.
    `\\d+\\.\\d+`, `Answer:\\s*\\d+`, `\\n\\n+` cost 1; `(?:foo|bar)+` 2; `(?s)<think>.*</think>` 9."""
    try:
        parser = importlib.import_module("re._parser")
        c = importlib.import_module("re._constants")
        tree = parser.parse(pattern)
    except Exception as e:  # noqa: BLE001  a private module: without it no pattern can be checked
        return f"it cannot be checked for backtracking ({type(e).__name__})", 0
    probes = set(_STOP_REGEX_PROBES)

    def collect(items) -> None:  # every literal and range end, so two overlapping ranges share a probe
        for op, av in items:
            if op in (c.LITERAL, c.NOT_LITERAL):
                probes.update({chr(av), chr(av).lower(), chr(av).upper()})
            elif op is c.RANGE:
                probes.update({chr(av[0]), chr(av[1])})
            elif op is c.IN or isinstance(av, parser.SubPattern):
                collect(av)
            elif isinstance(av, (tuple, list)):
                for x in av:
                    if isinstance(x, parser.SubPattern):
                        collect(x)
                    elif isinstance(x, list):
                        for y in x:
                            if isinstance(y, parser.SubPattern):
                                collect(y)

    collect(tree)

    ordered = sorted(probes)
    ords = [ord(p) for p in ordered]
    categories: dict[str, frozenset] = {}
    fold = bool(tree.state.flags & re.IGNORECASE) or "(?" in pattern  # a case-blind part may be scoped: (?i:...)

    def member(op, av) -> frozenset:
        """The character set of the one-character item (op, av), as the probes it matches (either case under
        IGNORECASE)."""
        if op is c.LITERAL:
            return frozenset({chr(av), chr(av).lower(), chr(av).upper()} if fold else {chr(av)})
        if op is c.NOT_LITERAL:
            return frozenset(probes - {chr(av)})
        if op is c.ANY:
            return frozenset(probes)
        hit: set = set()
        neg = False
        for o, a in av:  # IN
            if o is c.NEGATE:
                neg = True
            elif o is c.LITERAL:
                hit.add(chr(a))
            elif o is c.RANGE:
                hit.update(ordered[bisect.bisect_left(ords, a[0]) : bisect.bisect_right(ords, a[1])])
            elif o is c.CATEGORY:
                name = str(a).removeprefix("CATEGORY_").removeprefix("UNI_").removeprefix("LOC_")
                if name not in categories:
                    rx = _STOP_REGEX_CATEGORY.get(name)
                    categories[name] = frozenset(probes if rx is None else (p for p in probes if rx.match(p)))
                hit |= categories[name]
            else:
                hit |= probes
        if fold:
            hit |= {y for x in hit for y in (x.lower(), x.upper())}
        return frozenset(probes - hit if neg else probes & hit)

    everything = frozenset(probes)

    def chars(items) -> frozenset:
        """Every character `items` can consume."""
        out: set = set()
        for op, av in items:
            if op in (c.LITERAL, c.NOT_LITERAL, c.ANY, c.IN):
                out |= member(op, av)
            elif op is c.SUBPATTERN:
                out |= chars(av[3])
            elif op is c.ATOMIC_GROUP:
                out |= chars(av)
            elif op in (c.MAX_REPEAT, c.MIN_REPEAT, c.POSSESSIVE_REPEAT):
                out |= chars(av[2])
            elif op is c.BRANCH:
                for alt in av[1]:
                    out |= chars(alt)
            elif op is c.GROUPREF_EXISTS:
                out |= chars(av[1]) | (chars(av[2]) if av[2] is not None else frozenset())
            elif op is c.GROUPREF:
                out |= everything
        return frozenset(out)

    def one_way(items) -> bool:
        """Whether `items` can match a given text in one way only: a fixed length, no back reference, and every
        alternation's branches starting with characters no other branch starts with."""
        lo, hi = items.getwidth()
        if lo != hi:
            return False
        for op, av in items:
            if op is c.SUBPATTERN and not one_way(av[3]):
                return False
            if op in (c.GROUPREF, c.GROUPREF_EXISTS):
                return False
            if op in (c.MAX_REPEAT, c.MIN_REPEAT, c.POSSESSIVE_REPEAT) and (av[0] != av[1] or not one_way(av[2])):
                return False  # a variable count matches its text more than one way even when its width is fixed
            if op is c.BRANCH:
                firsts = [first(alt) for alt in av[1]]
                if any(not f or alt.getwidth()[0] == 0 for f, alt in zip(firsts, av[1], strict=True)) or any(
                    firsts[i] & firsts[j] for i in range(len(firsts)) for j in range(i)
                ):
                    return False
                if not all(one_way(alt) for alt in av[1]):
                    return False
        return True

    def first(items) -> frozenset:
        """The characters a match of `items` can start with (empty when it matches only the empty text)."""
        out: set = set()
        for op, av in items:
            if op in (c.LITERAL, c.NOT_LITERAL, c.ANY, c.IN):
                return frozenset(out | member(op, av))
            if op is c.SUBPATTERN:
                out |= first(av[3])
            elif op is c.ATOMIC_GROUP:
                out |= first(av)
            elif op in (c.MAX_REPEAT, c.MIN_REPEAT, c.POSSESSIVE_REPEAT):
                out |= first(av[2])
            elif op is c.BRANCH:
                for alt in av[1]:
                    out |= first(alt)
            elif op is c.GROUPREF or op is c.GROUPREF_EXISTS:
                return everything  # conservative
            if parser.SubPattern(tree.state, [(op, av)]).getwidth()[0] > 0:
                return frozenset(out)
        return frozenset(out)

    def steps(items) -> int:
        """The most steps the matcher takes to match `items`, a part that matches one way (one_way), once at a position:
        one per character and per check, a lookaround's part's own, a fixed count's that many times, an alternation's
        longest branch and one more per other branch it tries, and two per capturing group, which the matcher marks at
        both ends: (\\w)+@ took 2.8 times as long as \\w+@ over 2048 characters."""
        n = 0
        for op, av in items:
            if op is c.SUBPATTERN:
                n += steps(av[3]) + (2 if av[0] is not None else 0)
            elif op in (c.ASSERT, c.ASSERT_NOT):
                n += 2 + steps(av[1])  # the check itself (two steps, as in scan), then its part
            elif op is c.ATOMIC_GROUP:
                n += steps(av)
            elif op in (c.MAX_REPEAT, c.MIN_REPEAT, c.POSSESSIVE_REPEAT):
                n += av[1] * steps(av[2])
            elif op is c.BRANCH:
                n += max(steps(alt) for alt in av[1]) + len(av[1]) - 1
            else:
                n += 1
        return n

    def walked(live: list[tuple[frozenset, int]], n: int) -> list[tuple[frozenset, int]]:
        """`live` n steps further on: each repeat walks them again at every character it gives back."""
        out = [(x, k + n) for x, k in live]
        longest[0] = max([longest[0], *(k for _, k in out)])
        return out

    def merged(live: list[tuple[frozenset, int]]) -> list[tuple[frozenset, int]]:
        """The repeats live after any of several branches: each once, with its longest walk."""
        best: dict[frozenset, int] = {}
        for x, k in live:
            best[x] = max(best.get(x, 0), k)
        return list(best.items())

    def scan(items, live: list[tuple[frozenset, int]]) -> list[tuple[frozenset, int]]:
        """Walk `items` left to right with the variable repeats still able to take more (`live`: each one's characters,
        and the steps taken since it, its walk): raise _Backtracking at a shape above; return what is live after them."""
        for op, av in items:
            if op in (c.LITERAL, c.NOT_LITERAL, c.ANY, c.IN):
                s = member(op, av)
                live = walked([(x, k) for x, k in live if x & s], 1)  # a character neither repeat can take ends it
            elif op is c.AT:
                live = walked(live, 1)
            elif op is c.SUBPATTERN:
                # A capturing group's two marks are steps too, run again at every character a live repeat gives back:
                # \w+ then 64 empty groups then @ took 51 times as long as \w+@ over 2048 characters
                mark = 1 if av[0] is not None else 0
                live = walked(scan(av[3], walked(live, mark)), mark)
            elif op in (c.ASSERT, c.ASSERT_NOT):
                if not one_way(av[1]):
                    raise _Backtracking(
                        "it has a lookaround that can match more than one way or texts of different lengths (as "
                        "(?=.*x) or (?!a|ab) do), which Python's backtracking matcher runs again at every position a "
                        "repeat around it tries; a lookaround must match one way, at one length"
                    )
                scan(av[1], [])
                # it takes no character, so a repeat before it does not end. The check itself costs two steps, its
                # part empty or not: \w+ then 200 of (?=) then @ took 405 times as long as \w+@ over 2048 characters
                live = walked(live, 2 + steps(av[1]))
            elif op is c.ATOMIC_GROUP:
                live = scan(av, live)  # it gives nothing back, but a repeat before it runs it again
            elif op is c.BRANCH:
                firsts = [first(alt) for alt in av[1]]
                null = [alt.getwidth()[0] == 0 for alt in av[1]]  # can match the empty text, whatever it starts with
                # a branch that can be empty, or can start as an earlier one does, is one more way at the same position
                ways[0] *= 1 + sum(
                    1
                    for i, f in enumerate(firsts)
                    if i and any(null[i] or null[j] or not f or not firsts[j] or f & firsts[j] for j in range(i))
                )
                if ways[0] > MAX_STOP_REGEX_COST:
                    raise _Backtracking(
                        f"it has alternations whose branches can start alike (as (a|a) or (?:.|x) do), more than "
                        f"{MAX_STOP_REGEX_COST} ways to match a text, which Python's backtracking matcher tries one by one"
                    )
                out: list[tuple[frozenset, int]] = []
                for alt in av[1]:
                    out += scan(alt, list(live))
                live = walked(merged(out), len(av[1]) - 1)
            elif op is c.GROUPREF_EXISTS:
                # The test of the group is a step, run again at every character a live repeat gives back, whichever
                # branch follows: () then \w+ then 100 of (?(1)|) then @ took 49 times as long as \w+@
                live = walked(live, 1)
                out = scan(av[1], list(live))
                # With no "no" branch, an unset group matches the empty text, so the repeats before it stay live:
                # (x)?a*(?(1)b)a*c is a*a*c when group 1 is unset
                out += list(live) if av[2] is None else scan(av[2], list(live))
                live = merged(out)
            elif op in (c.MAX_REPEAT, c.MIN_REPEAT, c.POSSESSIVE_REPEAT):
                lo, hi, body = av
                if lo == hi == 1:
                    live = scan(body, live)
                    continue
                # `?` too (an optional empty part is a second way), and an exact count: re runs every mandatory
                # iteration of an empty body, so (?:){1000000000}X spends seconds and memory on any text
                if (hi > 1 or lo != hi) and body.getwidth()[1] == 0:
                    raise _Backtracking("it repeats a part that matches only the empty text")
                if hi > 1 and not one_way(body):
                    raise _Backtracking(
                        "it repeats a part that can match more than one way (as (a+)+ or (a|a)* do), which Python's "
                        "backtracking matcher can take exponential time over"
                    )
                if lo == 0 < hi and body.getwidth()[0] == 0 and op is not c.POSSESSIVE_REPEAT:
                    # An optional part that can match the empty text itself matches it two ways, taken empty and
                    # skipped, as an alternation with an empty branch does: sixteen of (?:b?)? (?:c?)? ... in a row
                    # are 65,536 ways to try at every position
                    ways[0] *= 2
                    if ways[0] > MAX_STOP_REGEX_COST:
                        raise _Backtracking(
                            f"it has optional parts that can match the empty text themselves (as (?:b?)? does) or "
                            f"alternations whose branches can start alike, more than {MAX_STOP_REGEX_COST} ways to match "
                            "a text, which Python's backtracking matcher tries one by one"
                        )
                scan(body, [])
                # An iterated part's steps past the characters it takes (a lookaround's, an alternation's tries): the
                # matcher takes them for every iteration, so for about every character the repeat takes.
                own = steps(body) - body.getwidth()[0] if hi > 1 else 0
                longest[0] = max(longest[0], own)
                s = first(body)  # a character a live repeat cannot take ends it, so only the first one can be shared
                if lo == hi:
                    if lo > 0:
                        live = [(x, k) for x, k in live if x & s]
                    live = walked(live, lo * steps(body))
                    continue
                if any(x & s for x, _ in live):
                    raise _Backtracking(
                        "it has two repeats in a row that can take the same characters (as a*a* or \\d+\\s*\\d+ do), "
                        "which Python's backtracking matcher can take time over that grows with a power of the text's "
                        "length"
                    )
                # None live overlaps s: a mandatory iteration ends them, an optional one is one step more. A possessive
                # repeat gives nothing back, so it is not live after.
                live = [] if lo > 0 else walked(live, 1)
                if op is not c.POSSESSIVE_REPEAT:
                    live.append((chars(body), own))
            elif op is c.GROUPREF:
                if live:
                    raise _Backtracking(
                        "it has a back reference after a repeat that can take the same characters, which Python's "
                        "backtracking matcher can take time over that grows with a power of the text's length"
                    )
                live = [(everything, 0)]
            else:
                raise _Backtracking(f"it uses {op}, which the backtracking check does not know")
        return live

    ways = [1]  # the product over the alternations scanned so far
    longest = [0]  # the longest walk of any repeat (walked)
    try:
        scan(tree, [])
    except _Backtracking as e:
        return str(e), 0
    except RecursionError:
        return "it nests too deeply to be checked for backtracking", 0
    cost = ways[0] * (1 + longest[0])
    if cost > MAX_STOP_REGEX_COST:
        why = (
            f"it can take {cost} times as long to search as a single repeat (\\w+@) does, more than "
            f"{MAX_STOP_REGEX_COST}: Python's backtracking matcher walks a part after a repeat that the repeat could "
            f"also take, and a lookaround after a repeat or inside one, again at every character the repeat gives back "
            f"({longest[0]} steps here), once for each of the {ways[0]} ways its alternations match"
        )
        return why, cost
    return None, cost


def _stop_rules(body: dict) -> StopRules:
    """The request's StopRules, checked: 400 for a pattern that does not compile or that _search_cost refuses, for
    patterns that cost more than MAX_STOP_REGEX_REQUEST_COST in all, counted once for each of the request's `n` choices
    (each has its own detokenizer, which searches every pattern at each of its streamed pieces), and for keep or
    skip_special_tokens that is not a boolean."""
    rx = body.get("stop_regex")
    rx = [] if rx is None else [rx] if isinstance(rx, str) else rx
    if not (isinstance(rx, list) and all(isinstance(x, str) and x for x in rx)):
        raise _bad("stop_regex must be a non-empty string or a list of them")
    if len(rx) > MAX_STOP_REGEX or any(len(x) > MAX_STOP_REGEX_CHARS for x in rx):
        raise _bad(f"stop_regex takes at most {MAX_STOP_REGEX} patterns of at most {MAX_STOP_REGEX_CHARS} characters")
    compiled = []
    total = 0
    for x in rx:
        try:
            compiled.append((re.compile(x), _match_width(x)))
        except (re.error, RecursionError, OverflowError) as e:
            raise _bad(f"stop_regex {x!r} is not a valid regular expression: {e}") from None
        why, cost = _search_cost(x)
        if why is not None:
            raise _bad(f"stop_regex {x!r} is refused: {why}")
        total += cost
    n = _int(body, "n", 1, 1, MAX_N) if rx else 1
    if total * n > MAX_STOP_REGEX_REQUEST_COST:
        each = f" for each of the request's {n} choices, {total * n} in all" if n > 1 else ""
        raise _bad(
            f"stop_regex patterns are refused: together they can take {total} times as long to search as a single "
            f"repeat (\\w+@){each}, more than {MAX_STOP_REGEX_REQUEST_COST}, at every streamed piece of the output; "
            f"send fewer or simpler patterns{', or fewer choices' if n > 1 else ''}"
        )
    include, no_trim = _flag(body, "include_stop_str_in_output"), _flag(body, "no_stop_trim")  # both checked, always
    keep = include or no_trim
    return StopRules(tuple(compiled), keep, _flag(body, "skip_special_tokens", True))


def _fanout(body: dict, params: SamplingParams) -> list[SamplingParams]:
    """One SamplingParams per choice (`n`, default 1). best_of is accepted only when it asks for no more than n (it would
    rank extra candidates by their logprob, which no request here returns). A seed gives choice i the seed + i, so the
    choices differ and each is reproducible; without one each choice draws its own noise, keyed by its own request id."""
    n = _int(body, "n", 1, 1, MAX_N)
    best_of = _int(body, "best_of", n, 1)
    if best_of != n:
        raise _bad(f"not supported: best_of {best_of} with n {n}; send best_of equal to n, or leave it out")
    if params.seed is not None and params.seed + n - 1 > _INT64_MAX:
        raise _bad(f"seed must be at most {_INT64_MAX - n + 1} with n {n}: choice i draws with seed + i")
    if n == 1:
        return [params]
    return [params if params.seed is None else dataclasses.replace(params, seed=params.seed + i) for i in range(n)]


# A role test naming "developer" in a Jinja template: `m.role == 'developer'`, `message['role'] != "developer"`,
# `role in ['system', 'developer']`. The word in prose or in an emitted string is not one.
_DEVELOPER_ROLE = re.compile(r"""role['"\]]*\s*(?:==|!=|in)\s*[\[(]?[^\])\n%}]*?['"]developer['"]""")


def template_knows_developer(tok) -> bool:
    """Whether the tokenizer's chat template (one, or a dict of named ones) has a branch for role "developer"."""
    t = getattr(tok, "chat_template", None)
    return any(
        _DEVELOPER_ROLE.search(x) for x in ([t] if isinstance(t, str) else (t or {}).values()) if isinstance(x, str)
    )


def _template_ids(tok, messages: list, kwargs: dict) -> list[int]:
    import jinja2

    try:
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **kwargs)
    except jinja2.TemplateError as e:  # the template's own raise_exception, on messages it cannot render
        raise _bad(f"the chat template refused the messages: {e}") from None
    if hasattr(ids, "keys"):  # transformers 5 returns a BatchEncoding, not a list
        ids = ids["input_ids"]
    return list(ids)


# apply_chat_template's own arguments: the server sets them from the request (messages, tools) or fixes them.
_TEMPLATE_ARGS = {
    "conversation",
    "messages",
    "tools",
    "documents",
    "add_generation_prompt",
    "continue_final_message",
    "tokenize",
    "chat_template",
    "return_dict",
    "return_assistant_tokens_mask",
    "tokenizer_kwargs",
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
}
# GLM-5.3-Flash's template (chat_template.jinja at eb9eb208) renders reasoning_effort "low" or "high" as that effort
# and any other value as "Max", its default: every other value would be answered at Max without a word.
REASONING_EFFORTS = ("low", "high", "max")
# Qwen3.8-27B's template takes "xhigh" (its default), "medium" or "low" and raises on anything else; DeepSeek-V4.1's
# takes "low", "medium", "high" (its default) or "max", or an integer from 1 to 100 (a bool is no integer here).
QWEN_REASONING_EFFORTS = ("xhigh", "medium", "low")
DEEPSEEK_REASONING_EFFORTS = ("low", "medium", "high", "max")


def reasoning_effort_error(reasoning: str, effort) -> str | None:
    """None when the chat template of the model whose reasoning parser is `reasoning` honours `effort`, else why not.
    The names are serve/parsers.py's reasoning parsers, which identify the families (trnrt/models/families.py)."""
    if reasoning == "qwen3":
        if effort in QWEN_REASONING_EFFORTS:
            return None
        return f"reasoning_effort must be one of {', '.join(QWEN_REASONING_EFFORTS)} (xhigh is the default)"
    if reasoning == "deepseek_v41":
        if effort in DEEPSEEK_REASONING_EFFORTS or (
            isinstance(effort, int) and not isinstance(effort, bool) and 1 <= effort <= 100
        ):
            return None
        return (
            f"reasoning_effort must be one of {', '.join(DEEPSEEK_REASONING_EFFORTS)} or an integer from 1 to 100 "
            f"(high is the default)"
        )
    if effort in REASONING_EFFORTS:
        return None
    return (
        f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)} (max is the default); the chat "
        f"template answers any other value at max"
    )


@functools.lru_cache(maxsize=8)
def _variables(src: str) -> frozenset[str] | None:
    import jinja2.meta
    from transformers.utils.chat_template_utils import _compile_jinja_template

    try:
        return frozenset(jinja2.meta.find_undeclared_variables(_compile_jinja_template(src).environment.parse(src)))
    except Exception:  # noqa: BLE001  an unparseable template is answered by apply_chat_template itself
        return None


def template_variables(tok) -> set[str] | None:
    """The variables the tokenizer's chat template (one, or a dict of named ones) reads from its context, parsed with
    transformers' own Jinja environment; None if one cannot be parsed."""
    t = getattr(tok, "chat_template", None)
    out: set[str] = set()
    for src in [t] if isinstance(t, str) else (t or {}).values():
        v = _variables(src)
        if v is None:
            return None
        out |= v
    return out


def template_kwargs(tok, body: dict, reasoning: str = DEFAULT_REASONING_PARSER) -> tuple[dict, bool | None]:
    """The chat template's extra variables for a request: its chat_template_kwargs, plus a top-level reasoning_effort
    (the OpenAI field). 400 for a variable the template never reads, which would be ignored, and for a reasoning
    effort the model's template does not honour (reasoning_effort_error: `reasoning` is its reasoning parser's name,
    GLM-5.3-Flash's by default).

    enable_thinking is the exception: GLM-5.3-Flash's template has none and always opens the
    reasoning block. On a template without it, it is taken out and returned second, so chat_prompt can check it against
    the rendered prompt: the value the template renders anyway is accepted, the other refused."""
    kw = body.get("chat_template_kwargs")
    if kw is None:
        kw = {}
    if not isinstance(kw, dict):
        raise _bad("chat_template_kwargs must be an object")
    kw = dict(kw)
    taken = sorted(set(kw) & _TEMPLATE_ARGS)
    if taken:
        raise _bad(f"chat_template_kwargs cannot set {', '.join(taken)}: the server sets them from the request")
    effort = body.get("reasoning_effort")
    if effort is not None:
        if kw.get("reasoning_effort", effort) != effort:
            raise _bad("reasoning_effort and chat_template_kwargs.reasoning_effort differ")
        kw["reasoning_effort"] = effort
    used = template_variables(tok)
    if used is None:
        return kw, None
    thinking = None
    if "enable_thinking" in kw and "enable_thinking" not in used:
        thinking = kw.pop("enable_thinking")
        if not isinstance(thinking, bool) and thinking is not None:
            raise _bad("chat_template_kwargs.enable_thinking must be true or false")
    unread = sorted(k for k in kw if k not in used)
    if unread:
        raise _bad(f"the model's chat template does not use {', '.join(unread)}; it would be ignored")
    if "reasoning_effort" in kw:
        error = reasoning_effort_error(reasoning, kw["reasoning_effort"])
        if error:
            raise _bad(error)
    return kw, thinking


def _cached_ids(tok, messages: list, kwargs: dict, cache: PromptCache, session) -> list[int]:
    """_template_ids through the prompt token cache: the template renders the text, and the cache encodes it from the
    session's (or the same system prompt's) previous text, giving the ids _template_ids would (or, on an audit that
    finds otherwise, those ids, and the cache turns itself off)."""
    import jinja2

    try:
        text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
    except jinja2.TemplateError as e:
        raise _bad(f"the chat template refused the messages: {e}") from None
    key = session if isinstance(session, str) else None
    return cache.encode(text, key, served=lambda: _template_ids(tok, messages, kwargs))


def chat_prompt(
    tok, body: dict, cache: PromptCache | None = None, formats: tuple[str, str] | None = None
) -> tuple[list[int], dict]:
    """A /v1/chat/completions request's prompt ids, rendered by the model's chat template from its messages (assistant
    tool_calls arguments as objects: parsers.template_messages), and the StreamParser / parse_full arguments its output
    is parsed with. HTTPException 400 on a malformed request. With `cache` (TRNRT_PROMPT_CACHE_MB) the ids come through
    the prompt token cache, the same ids. `formats`: the (reasoning parser, tool-call parser) names of the served model
    (parsers.serving_names); None is GLM-5.3-Flash's, and the parse arguments then carry no format names."""
    messages = body.get("messages")
    if messages is None or messages == []:
        raise HTTPException(status_code=400, detail="messages is required")
    if not isinstance(messages, list):
        raise _bad("messages must be an array")
    try:
        messages = template_messages(messages, developer_to_system=not template_knows_developer(tok))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    kwargs, thinking = template_kwargs(tok, body, formats[0] if formats else DEFAULT_REASONING_PARSER)
    tool_choice = body.get("tool_choice")
    error = tool_choice_error(tool_choice)
    if error:
        raise HTTPException(status_code=400, detail=error)
    tools = body.get("tools")
    error = tools_error(tools)  # with tool_choice "none" too: a malformed field is refused whatever else is sent
    if error:
        raise _bad(error)
    parallel = _flag(body, "parallel_tool_calls", default=True)  # checked before the prompt is rendered
    if tool_choice == "none":
        tools = None  # rendered and parsed as if the request sent none, as before
    elif tools:
        kwargs["tools"] = tools
    if cache is not None and cache.off is None:
        ids = _cached_ids(tok, messages, kwargs, cache, body.get("session_id"))
    else:
        ids = _template_ids(tok, messages, kwargs)
    # With thinking on, the template opens the reasoning block in the prompt and the output starts inside it; with
    # thinking off it closes the block there, and the output starts with the answer. The block's start tag is the served
    # family's (`<think>` but for Amazon Ergo's `<ctrl1>`).
    start = REASONING_PARSERS[formats[0]].start if formats else THINK_OPEN
    tail = tok.decode(ids[-4:]).rstrip()
    if thinking is not None and thinking != tail.endswith(start):
        raise _bad(
            f"this model's chat template has no enable_thinking: thinking is always "
            f'{"on" if tail.endswith(start) else "off"}. For less reasoning send reasoning_effort "low"'
        )
    # parallel_tool_calls=False keeps only the first call.
    parse = {
        "tools": bool(tools),
        "thinking_open": tail.endswith(start),
        "tool_defs": tools,
        "parallel_tool_calls": parallel,
    }
    if formats is not None:
        parse["reasoning"], parse["tool_parser"] = formats
    return ids, parse


async def _body(http: HTTPRequest) -> dict:
    """The request's JSON object; 400 for anything else (FastAPI's raw request would answer malformed JSON 500)."""
    try:
        body = await http.json()
    except ValueError:  # json.JSONDecodeError and UnicodeDecodeError
        raise _bad("the request body must be a JSON object") from None
    if not isinstance(body, dict):
        raise _bad("the request body must be a JSON object")
    return body


async def _disconnected(http: HTTPRequest) -> None:
    """Returns once the client has gone away. The body is read already, so the next
    ASGI message is the disconnect."""
    while (await http.receive())["type"] != "http.disconnect":
        pass


async def _unless_disconnected(http: HTTPRequest, aw):
    """`aw`'s result, or None if the client disconnected first (aw is then cancelled). aw's exceptions propagate."""
    task = asyncio.ensure_future(aw)
    gone = asyncio.ensure_future(_disconnected(http))
    try:
        await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:  # this handler was cancelled itself
        task.cancel()
        raise
    finally:
        gone.cancel()
    if not task.done():  # the client went away first
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return None
    return task.result()


class EngineError(Exception):
    """An engine request failed after it was accepted: `detail`, the HTTP `status` and whether a full queue displaced it
    (_Submit)."""

    def __init__(self, detail: str, status: int, queue_full: bool = False):
        super().__init__(detail)
        self.detail, self.status, self.queue_full = detail, status, queue_full

    def http(self) -> HTTPException:
        """The HTTPException a non-streaming handler raises for it (a displaced request's 503 keeps QUEUE_FULL_HEADER)."""
        return _error(self.detail, self.status, self.queue_full)


class Run:
    """The engine requests of one HTTP request: `n` choices of one prompt (OpenAI's `n`), each its own engine request,
    sharing the prompt. The prefix cache makes the copies cheap: their shared prompt pages become a checkpoint target of
    the first one the scheduler admits (_junctions_ahead when they are queued together; _mark_running_junctions when one
    arrives while the first prefills), and the others wait until they can resume from it (_prefix_in_progress,
    engine/scheduler.py), so the prompt is computed once and each other choice computes only its last partial page.
    Their tokens arrive tagged with the choice's index on one queue.

    Each choice has its own detokenizer (stop strings, stop_regex, skip_special_tokens) and, for a chat request, its own
    GLM parser. A choice the host stops (a stop_regex match) is aborted in the engine. Whatever ends the run early (an
    error, a client gone, a consumer that stops reading) aborts every choice still running (close)."""

    def __init__(
        self,
        loop_: EngineLoop,
        tok,
        prompt_ids: list[int],
        params: list[SamplingParams],
        session_id,
        rules: StopRules,
        eos: tuple[int, ...] = (),
        parse: dict | None = None,
        priority: int | None = None,
        stream: bool = False,
    ):
        self.loop_, self.tok, self.prompt_ids, self.params = loop_, tok, prompt_ids, params
        self.priority, self.stream = priority, stream
        self.session_id, self.rules, self.parse = session_id, rules, parse
        n = len(params)
        self.q: asyncio.Queue = asyncio.Queue()
        self.subs: list[_Submit] = []
        self.reqs: list[Request | None] = [None] * n
        self.detoks: list[_Detok] = []
        self.parsers = [StreamParser(**parse) for _ in range(n)] if parse is not None else []
        # The ids whose token ends a request without being part of its text (EOS and the request's stop ids).
        self.stop_ids = [frozenset(eos) | frozenset(p.stop_token_ids) for p in params]
        self.ids: list[list[int]] = [[] for _ in range(n)]
        self.text = [""] * n
        self.lps: list[list] = [[] for _ in range(n)]
        self.finish: list[str | None] = [None] * n
        self.created = int(time.time())
        self._early: list = []  # tokens that arrived while start() still waited for another choice's acceptance
        self._open = n
        self.completed = False

    @property
    def n(self) -> int:
        return len(self.params)

    @property
    def rid(self) -> str:
        return self.subs[0].rid

    async def start(self) -> None:
        """Hand every choice to the engine and wait until each is accepted. HTTPException (the engine's status) if one is
        not: the others are aborted, so no choice runs for a request that is answered with an error."""
        try:
            for i, p in enumerate(self.params):
                self.subs.append(
                    self.loop_.submit(
                        self.prompt_ids,
                        p,
                        self.session_id,
                        out=_Tagged(self.q, i),
                        priority=self.priority,
                        stream=self.stream,
                    )
                )
            waiting = set(range(self.n))
            while waiting:
                i, item = await self.q.get()
                if item[0] == "error":
                    raise _error(*item[1:])  # a full queue's 503 keeps QUEUE_FULL_HEADER
                if item[0] == "accepted":
                    self.reqs[i] = item[1]
                    waiting.discard(i)
                else:
                    self._early.append((i, item))
        except BaseException:
            self.close()
            raise
        for sub in self.subs:
            self.detoks.append(
                _Detok(
                    self.tok,
                    sub.params.stop,
                    incremental=True,
                    rid=sub.rid,
                    regexes=self.rules.regexes,
                    keep=self.rules.keep,
                    skip_special=self.rules.skip_special,
                    protect=sub.params.min_tokens,
                )
            )

    def close(self) -> None:
        """Abort every choice that has not finished (idempotent; nothing once the run completed)."""
        if self.completed:
            return
        for i, sub in enumerate(self.subs):
            if self.finish[i] is None:
                self.loop_.abort(sub.rid)

    async def deliveries(self):
        """(choice index, new text, finish reason or None, (id, logprob entry) pairs or None) per delivery, until every
        choice has finished. EngineError if the engine fails a choice; close() runs on any early exit."""
        try:
            while self._open:
                i, item = self._early.pop(0) if self._early else await self.q.get()
                if item[0] == "error":
                    raise EngineError(*item[1:])
                if self.finish[i] is not None:  # a choice the host stopped: the tokens it made before its abort
                    continue
                _, ids, finish, lps = item
                self.ids[i] += ids
                if lps is not None:
                    self.lps[i] += zip(ids, lps)
                d = self.detoks[i]
                drop = finish == "stop" and not self.rules.keep and bool(ids) and ids[-1] in self.stop_ids[i]
                text = d.push(ids, finish is not None, drop_last=drop)
                if d.matched is not None:
                    if finish is None:  # a stop_regex match: the engine knows nothing of it, so it ends there as a stop
                        self.loop_.abort(self.subs[i].rid, finish="stop")
                    finish = "stop"
                self.text[i] += text
                if finish is not None:
                    self.finish[i] = finish
                    self._open -= 1
                yield i, text, finish, (list(zip(ids, lps)) if lps is not None else None)
            self.completed = True
        finally:
            self.close()

    async def parsed(self):
        """A chat run's deliveries through each choice's GLM parser: (index, delta dicts (StreamParser.push), finish
        reason as the chat API gives it (chat_finish_reason), logprob pairs or None)."""
        async for i, text, finish, pairs in self.deliveries():
            p = self.parsers[i]
            deltas = p.push(text, finish is not None)
            yield i, deltas, chat_finish_reason(finish, p.saw_tool), pairs

    async def wait(self, http: HTTPRequest) -> bool:
        """Every choice to its end (non-streaming); False if the client disconnected first (every choice is then
        aborted). EngineError if the engine fails one."""

        async def drain() -> bool:
            async for _ in self.deliveries():
                pass
            return True

        try:
            done = await _unless_disconnected(http, drain())
        except BaseException:
            self.close()
            raise
        return done is not None

    def message(self, i: int) -> tuple[dict, str | None]:
        """A finished chat choice's message (parse_full of its whole text, as the non-streaming chat API returns it) and
        its finish reason."""
        msg = parse_full(self.text[i], **(self.parse or {}))
        return msg, chat_finish_reason(self.finish[i], bool(msg.get("tool_calls")))

    def matched_stop(self, i: int) -> str | int | None:
        """The matched_stop of a finished choice: the stop string or stop_regex pattern that ended it, else the
        token id (EOS or a stop id) that did, else None (a length or an abort)."""
        d = self.detoks[i] if i < len(self.detoks) else None
        if d is not None and d.matched is not None:
            return d.matched
        ids = self.ids[i]
        if self.finish[i] == "stop" and ids and ids[-1] in self.stop_ids[i]:
            return ids[-1]
        return None

    def cached_tokens(self) -> int:
        """The prompt tokens resumed from the prefix cache: the fewest of any choice's, since the prompt is counted once
        (the choice that computed it)."""
        return min((max(r.num_cached_tokens, 0) for r in self.reqs if r is not None), default=0)

    def usage(self) -> dict:
        """OpenAI usage: the prompt counted once (as OpenAI counts it for n choices), every choice's output tokens."""
        out = sum(len(x) for x in self.ids)
        return {
            "prompt_tokens": len(self.prompt_ids),
            "completion_tokens": out,
            "total_tokens": len(self.prompt_ids) + out,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens()},
        }

    def reasoning_tokens(self, i: int) -> int | None:
        """The output tokens choice i spent reasoning: those before its first `</think>` (between `<think>` and it
        when the prompt did not open the block), counted on its ids; None if the tokenizer has no single id for the
        tags. The tags are the served family's reasoning format's (Amazon Ergo's `<ctrl1>` / `<ctrl2>`)."""
        fmt = REASONING_PARSERS[(self.parse or {}).get("reasoning", DEFAULT_REASONING_PARSER)]
        close = _tag_id(self.tok, fmt.end)
        ids = self.ids[i]
        if close is None:
            return None
        start = 0
        if not (self.parse or {}).get("thinking_open"):
            opening = _tag_id(self.tok, fmt.start)
            if opening is None or opening not in ids:
                return 0
            start = ids.index(opening) + 1
        end = ids.index(close, start) if close in ids[start:] else len(ids)
        return end - start


def _tag_id(tok, tag: str) -> int | None:
    """The id of a tag the tokenizer holds as one token (GLM's `<think>` and `</think>` are added tokens), else None."""
    ids = tok.encode(tag, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def build_app(
    engine: LLMEngine, model_name: str, preset: str | None = None, name: str = "engine", generation_config: str = "auto"
) -> FastAPI:
    """The server of one engine. `preset`: the --preset it was started with, for /server_info. `name` names its
    directory in the production log (TRNRT_PROD_DIR): `serve` gives each engine its own, by port. `generation_config`
    is --generation-config: "auto" takes the sampling defaults from the checkpoint's generation_config.json, "none"
    keeps the server's own."""
    if generation_config not in ("auto", "none"):
        raise ValueError(f"generation_config must be 'auto' or 'none', not {generation_config!r}")
    app = FastAPI(title="TrnRT")
    loop_ = EngineLoop(engine, name)
    tok = engine.tokenizer
    # A chat request's prompt is rendered and tokenized on one worker thread with its own tokenizer, not on the event
    # loop: GLM-5.3-Flash's template takes tens of milliseconds at 100K tokens, which would stall every other request's
    # stream, and two threads in one Hugging Face fast tokenizer can raise "Already borrowed".
    prompt_pool = ThreadPoolExecutor(1, thread_name_prefix="trnrt-prompt")
    prompt_tok = copy.deepcopy(tok)
    # TRNRT_PROMPT_CACHE_MB (serve/prompt_cache.py): a chat prompt's ids from the previous turn's; used on prompt_pool's
    # thread only, by the chat endpoint (/tokenize renders without it)
    prompt_cache = PromptCache.from_env(prompt_tok)
    gen_defaults = generation_defaults(getattr(engine, "model_path", None)) if generation_config == "auto" else {}
    if gen_defaults:
        logger.info("trnrt: sampling defaults from the checkpoint's generation_config.json: %s", gen_defaults)
    # The benchmark mode (synthetic acceptance) is announced on every response and in /health (serve/benchmark_mode.py)
    synth_al = getattr(getattr(engine, "cfg", None), "spec_synth_al", None)
    if synth_al is not None:
        logger.warning("trnrt: %s", benchmark_mode.banner(synth_al))
        app.add_middleware(benchmark_mode.HeaderMiddleware, value=lambda: benchmark_mode.header_value([synth_al]))

    @app.get("/health")
    async def health():
        err = loop_.health_error()
        if err is not None:  # the router and any supervisor stop sending to a dead engine
            failed: dict[str, object] = {"status": "failed", "error": err}
            if synth_al is not None:  # still said: what it served was not the model's text
                failed["benchmark_mode"] = benchmark_mode.health_block([synth_al])
            return JSONResponse(status_code=503, content=failed)
        if synth_al is not None:
            return {"status": "ok", "benchmark_mode": benchmark_mode.health_block([synth_al])}
        return {"status": "ok"}

    def live_gauges() -> dict:
        """GET /v1/stats's live state. kv_pages_used and kv_pages_total are the router's tie-break between engines
        (metrics.kv_pages); the rest is the scheduler, the speculation, the scheduling settings, the prompt token cache
        and the production log. Read without the engine thread: counts and settings only, nothing changed."""
        used, total = kv_pages(engine)
        gauges: dict = {"kv_pages_used": used, "kv_pages_total": total}
        spec = spec_stats(engine)
        if spec is not None:
            gauges["spec"] = spec
        s, cfg = engine.scheduler, engine.cfg
        sch = getattr(engine, "scheduling", None)
        gauges.update(
            running=len(s.running),
            waiting=len(s.waiting),
            seats=getattr(cfg, "max_num_seqs", None),
            cap=getattr(cfg, "max_running", None),
            kv_used_pct=100.0 * used / total if total else None,
            preemptions=getattr(s, "num_preemptions", 0),
            model=model_name,
            max_model_len=cfg.max_model_len,
            tp=cfg.tp,
            scheduling=dataclasses.asdict(sch) if sch is not None else None,
            prompt_cache=prompt_cache.stats() if prompt_cache is not None else {"on": False},
            prod=loop_.prodlog.status() if loop_.prodlog is not None else {"on": False},
            stats_errors=loop_.stats_errors,
        )
        return gauges

    @app.get("/v1/stats")
    async def stats():
        """The live gauges, and request rates and percentiles over recent windows, a 30-minute series and the recent
        requests (serve/stats.py), computed in a worker thread: sorting up to stats.RING records must not hold the
        event loop that delivers every stream's tokens."""
        return JSONResponse(await asyncio.to_thread(loop_.stats.snapshot, live_gauges()))

    @app.get("/dashboard")
    async def dashboard():
        return HTMLResponse(DASHBOARD_PAGE)

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(loop_.metrics.render(engine), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "trnrt"}]}

    eos = tuple(getattr(engine.mcfg, "eos_token_ids", ()) or ())
    # the reasoning and tool-call parsers of the served model's family (models/families.py); GLM-5.3-Flash's by default
    formats = serving_names(getattr(engine.mcfg, "architecture", None))[:2]

    async def start_run(body: dict, prompt_ids: list[int], params: SamplingParams, parse: dict | None = None) -> Run:
        """A request's choices handed to the engine and accepted (Run.start). parse: a chat request's parser arguments
        (chat_prompt), None for a completion. Every request field is checked before anything is queued."""
        rules = _stop_rules(body)
        choices = _fanout(body, params)
        # The per-request priority (engine/scheduler.py); an engine without priority scheduling refuses it (400)
        priority = _int(body, "priority", None, -_INT64_MAX - 1)
        run = Run(
            loop_, tok, prompt_ids, choices, body.get("session_id"), rules, eos, parse, priority, _flag(body, "stream")
        )
        await run.start()
        return run

    async def start_chat(body: dict) -> Run:
        """A /v1/chat/completions body's run: its prompt rendered on the prompt thread, its sampling checked, its choices
        accepted. The Responses and Messages APIs (serve/responses.py, serve/anthropic.py) translate into this."""
        ids, parse = await asyncio.get_running_loop().run_in_executor(
            prompt_pool, chat_prompt, prompt_tok, body, prompt_cache, formats
        )
        # max_tokens defaults to the rest of the context: reasoning at the template's default effort
        # (Max) can run long, and a smaller hidden default would cut the answer off
        room = max(engine.cfg.max_model_len - len(ids), 1)
        return await start_run(
            body, ids, _params(body, room, chat=True, vocab=loop_.vocab, defaults=gen_defaults), parse
        )

    async def _generate(http: HTTPRequest, body: dict, run: Run, chat: bool):
        stream, include_usage = _stream_flags(body)  # checked before the run started: raises nothing here
        created = run.created
        oid = ("chatcmpl-" if chat else "cmpl-") + run.rid
        obj = "chat.completion" if chat else "text_completion"

        def lp_block(lps):
            """OpenAI logprobs from (token id, (logprob, top ids, top logprobs)) pairs."""
            if lps is None:
                return None
            if chat:

                def entry(t, lp):
                    s = cast("str", tok.decode([t]))  # one id decodes to one string; the stubs also allow a list
                    return {"token": s, "logprob": lp, "bytes": list(s.encode())}

                return {
                    "content": [
                        dict(entry(t, lp), top_logprobs=[entry(i, v) for i, v in zip(ti, tl)])
                        for t, (lp, ti, tl) in lps
                    ]
                }
            return {
                "tokens": [tok.decode([t]) for t, _ in lps],
                "token_logprobs": [lp for _, (lp, _, _) in lps],
                "top_logprobs": [{tok.decode([i]): v for i, v in zip(ti, tl)} for _, (_, ti, tl) in lps],
            }

        def chunk(i: int, text: str, finish: str | None, lps=None) -> dict:
            if chat:
                choice = {"index": i, "delta": {"content": text} if text else {}, "finish_reason": finish}
            else:
                choice = {"index": i, "text": text, "finish_reason": finish}
            if lps is not None:
                choice["logprobs"] = lp_block(lps)
            if finish is not None:
                choice["matched_stop"] = run.matched_stop(i)
            return {
                "id": oid,
                "object": obj + (".chunk" if chat else ""),
                "created": created,
                "model": model_name,
                "choices": [choice],
            }

        def chat_chunks(i: int, deltas: list[dict], finish: str | None, pairs) -> list[dict]:
            if not deltas:
                return [chunk(i, "", finish, pairs)] if (finish or pairs) else []
            out = []
            for k, d in enumerate(deltas):
                last = k == len(deltas) - 1
                c = chunk(i, "", finish if last else None, pairs if last else None)
                c["choices"][0]["delta"] = d
                out.append(c)
            return out

        async def events():
            try:
                if chat:  # OpenAI's first chunk of each choice names the role
                    for i in range(run.n):
                        c = chunk(i, "", None)
                        c["choices"][0]["delta"] = {"role": "assistant", "content": ""}
                        yield f"data: {json.dumps(c)}\n\n"
                if chat:
                    async for i, deltas, finish, pairs in run.parsed():
                        for c in chat_chunks(i, deltas, finish, pairs):
                            yield f"data: {json.dumps(c)}\n\n"
                else:
                    async for i, text, finish, pairs in run.deliveries():
                        if text or finish or pairs:
                            yield f"data: {json.dumps(chunk(i, text, finish, pairs))}\n\n"
                if include_usage:  # OpenAI stream_options.include_usage: one last chunk, no choices
                    last = {
                        "id": oid,
                        "object": obj + (".chunk" if chat else ""),
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "usage": run.usage(),
                    }
                    yield f"data: {json.dumps(last)}\n\n"
                yield "data: [DONE]\n\n"
            except EngineError as e:
                yield f"data: {json.dumps({'error': {'message': e.detail, 'code': e.status}})}\n\n"
            finally:
                run.close()  # the generator is closed early when the client goes away: abort what still runs

        if stream:  # StreamingResponse closes events() when the client goes away, and its finally aborts
            return StreamingResponse(events(), media_type="text/event-stream")

        # Nothing cancels a plain response's handler when its client disconnects, so the request would hold its seat
        # until max_tokens: Run.wait watches for the disconnect, and aborts.
        try:
            if not await run.wait(http):
                return Response(status_code=499)  # nginx's "client closed request"; nobody reads it
        except EngineError as e:
            raise e.http() from None
        choices = []
        for i in range(run.n):
            if chat:
                msg, finish = run.message(i)
                choice = {"index": i, "message": msg, "finish_reason": finish}
            else:
                choice = {"index": i, "text": run.text[i], "finish_reason": run.finish[i]}
            if run.params[i].logprobs is not None:
                choice["logprobs"] = lp_block(run.lps[i])
            choice["matched_stop"] = run.matched_stop(i)
            choices.append(choice)
        return JSONResponse(
            {
                "id": oid,
                "object": obj,
                "created": created,
                "model": model_name,
                "choices": choices,
                "usage": run.usage(),
            }
        )

    @app.post("/v1/completions")
    async def completions(http: HTTPRequest):
        body = await _body(http)
        _refuse_unknown(body, chat=False)
        prompt = body.get("prompt", "")
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            ids = prompt
        elif isinstance(prompt, str):
            ids = tok(prompt)["input_ids"]
        else:
            raise HTTPException(status_code=400, detail="prompt must be a string or a list of token ids")
        # max_tokens defaults to 16, the OpenAI completions API's default
        params = _params(body, 16, chat=False, vocab=loop_.vocab, defaults=gen_defaults)
        _stream_flags(body)  # checked before anything is queued
        return await _generate(http, body, await start_run(body, ids, params), chat=False)

    @app.post("/v1/chat/completions")
    async def chat(http: HTTPRequest):
        body = await _body(http)
        _refuse_unknown(body, chat=True)
        _stream_flags(body)  # checked before anything is queued
        return await _generate(http, body, await start_chat(body), chat=True)

    # /tokenize and /detokenize (also under /v1). A chat request is rendered exactly as
    # /v1/chat/completions renders it (chat_prompt), so `count` is what the engine would be sent; a prompt is encoded as
    # /v1/completions encodes it. Both run on the prompt thread with its tokenizer, as a chat prompt does: never on the
    # event loop, and never in a second thread inside one tokenizer.
    def tokenize(body: dict) -> dict:
        if (body.get("prompt") is None) == (body.get("messages") is None):
            raise _bad("exactly one of prompt or messages is required")
        if body.get("messages") is not None:
            # The fields chat refuses unless neutral (_NEUTRAL) and that change the rendered prompt.
            for key in ("add_generation_prompt", "continue_final_message"):
                if not _neutral(body.get(key), _NEUTRAL[key]):
                    raise _bad(f"{key} is not supported; send the request without it")
            ids, _ = chat_prompt(prompt_tok, body, formats=formats)
            seqs, batch = [ids], False
        else:
            prompt = body["prompt"]
            batch = isinstance(prompt, list)
            texts = prompt if batch else [prompt]
            if not texts or not all(isinstance(t, str) for t in texts):
                raise _bad("prompt must be a string or a non-empty list of strings")
            special = _flag(body, "add_special_tokens", True)
            seqs = [list(prompt_tok(t, add_special_tokens=special)["input_ids"]) for t in texts]
        out: dict = {
            "tokens": seqs if batch else seqs[0],
            "count": [len(s) for s in seqs] if batch else len(seqs[0]),
            "max_model_len": engine.cfg.max_model_len,
        }
        if _flag(body, "return_token_strs"):
            strs = [prompt_tok.convert_ids_to_tokens(s) for s in seqs]
            out["token_strs"] = strs if batch else strs[0]
        return out

    def detokenize(body: dict) -> dict:
        tokens = body.get("tokens")
        batch = isinstance(tokens, list) and bool(tokens) and all(isinstance(s, list) for s in tokens)
        seqs: list = cast("list", tokens) if batch else [tokens]
        if not all(isinstance(s, list) and all(type(t) is int and 0 <= t < loop_.vocab for t in s) for s in seqs):
            raise _bad(f"tokens must be a list of token ids in [0, {loop_.vocab}), or a list of such lists")
        skip = _flag(body, "skip_special_tokens", True)
        texts = [prompt_tok.decode(s, skip_special_tokens=skip) for s in seqs]
        text = texts if batch else texts[0]
        return {"text": text, "prompt": text}  # the same text under both names

    @app.post("/tokenize")
    @app.post("/v1/tokenize")
    async def tokenize_route(http: HTTPRequest):
        body = await _body(http)
        return await asyncio.get_running_loop().run_in_executor(prompt_pool, tokenize, body)

    @app.post("/detokenize")
    @app.post("/v1/detokenize")
    async def detokenize_route(http: HTTPRequest):
        body = await _body(http)
        return await asyncio.get_running_loop().run_in_executor(prompt_pool, detokenize, body)

    from . import native  # here, not at the top: native imports this module

    native.add_routes(
        app,
        loop_,
        model_name=model_name,
        preset=preset,
        prompt_pool=prompt_pool,
        prompt_tok=prompt_tok,
        gen_defaults=gen_defaults,
    )

    # The Responses and Messages APIs, translated into the chat path (start_chat). Imported here: both import this module.
    from . import anthropic, responses

    @app.post("/v1/responses")
    async def responses_route(http: HTTPRequest):
        body = await _body(http)
        return await responses.respond(http, body, start_chat, model_name)

    @app.get("/v1/responses/{response_id}")
    @app.delete("/v1/responses/{response_id}")
    @app.post("/v1/responses/{response_id}/cancel")
    async def stored_response(response_id: str):
        raise responses.not_stored(response_id)

    @app.post("/v1/messages")
    async def messages_route(http: HTTPRequest):
        try:
            body = await _body(http)
            return await anthropic.respond(http, body, start_chat, model_name)
        except HTTPException as e:  # Anthropic's error shape
            return anthropic.error_response(e)

    def count_tokens(body: dict) -> dict:
        """Anthropic's count_tokens: the prompt the same request to /v1/messages would send the engine, rendered on the
        prompt thread as a chat prompt is (/tokenize counts the same way)."""
        ids, _ = chat_prompt(prompt_tok, anthropic.to_chat(body), formats=formats)
        return {"input_tokens": len(ids)}

    @app.post("/v1/messages/count_tokens")
    async def count_tokens_route(http: HTTPRequest):
        try:
            body = await _body(http)
            return await asyncio.get_running_loop().run_in_executor(prompt_pool, count_tokens, body)
        except HTTPException as e:
            return anthropic.error_response(e)

    return app

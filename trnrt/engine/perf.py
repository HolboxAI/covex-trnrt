"""Where an engine's wall time goes, in counters cheap enough to keep on while serving (GET /v1/stats, gauges.perf).

A step (LLMEngine.step) schedules and launches step N + 1, then reads step N back, so its wall time splits into:
- schedule: the scheduler's host work, including the host cache's moves (below);
- launch: queuing the step's graph calls (a launch also waits when too many executions are outstanding, LaunchBound);
- drain: reading step N back, which waits for the device to finish it.

The host cache's moves happen inside schedule:
- a restore (Scheduler._restore) copies pages and a state checkpoint from host memory into fresh device rows. Before
  the copy, the runner waits for every call in flight (ModelRunner._settle): `settle_s` is that wait, during which the
  device still works; `copy_s` is the copy itself, during which nothing new is queued, so the device idles once the
  step in flight is done. With TRNRT_RESTORE_OVERLAP=1 a restore whose rows the step in flight cannot touch skips the
  wait (`overlapped`); one that could touch them still waits (`conflicts`);
- an offload (HostTier.offload: a radix eviction) copies device pages to host memory.

TRNRT_GRAPH_TIMING=1 (benchmarks only, never while measuring a curve): every graph call is waited for before and after
it runs, so `graphs` holds each graph key's device time, and with TRNRT_GRAPH_TIMING=2 also each prefill piece's
(ModelRunner._piecewise: prep, every run of layers, post). Waiting serializes host and device, so a step is slower.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager


def graph_timing() -> int:
    """TRNRT_GRAPH_TIMING: 0 off, 1 per graph call, 2 also per prefill piece."""
    try:
        return max(0, int(os.environ.get("TRNRT_GRAPH_TIMING", "0") or 0))
    except ValueError:
        return 0


def restore_overlap() -> bool:
    """TRNRT_RESTORE_OVERLAP=1: a host-cache restore whose rows the step in flight cannot touch does not wait for it."""
    return os.environ.get("TRNRT_RESTORE_OVERLAP", "0").strip().lower() in ("1", "true", "yes", "on")


class Timer:
    """A total of seconds and a count."""

    __slots__ = ("n", "s")

    def __init__(self) -> None:
        self.n = 0
        self.s = 0.0

    def add(self, seconds: float, n: int = 1) -> None:
        self.s += seconds
        self.n += n

    @contextmanager
    def time(self):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.add(time.perf_counter() - t)

    def asdict(self) -> dict:
        return {"n": self.n, "s": round(self.s, 6)}


class Perf:
    """One engine's counters (rank 0). Every field only grows; GET /v1/stats reads them without a lock (plain numbers)."""

    def __init__(self) -> None:
        self.started = time.time()
        self.step, self.schedule, self.launch, self.drain = Timer(), Timer(), Timer(), Timer()
        self.steps_with_prefill = 0
        self.prefill_chunks = 0
        self.prefill_tokens = 0
        self.decode_rows = 0
        # host cache moves
        self.restore = Timer()  # whole restores (Scheduler._restore's moves), seconds on the host
        self.restore_pages = 0
        self.restore_ckpts = 0
        self.restore_overlapped = 0  # restores that skipped the wait for the step in flight
        self.restore_conflicts = 0  # restores that had to wait: the step in flight touches a row they write
        self.offload = Timer()  # radix evictions moved to host memory
        self.offload_pages = 0

    def on_step(self, seconds: float, decode_rows: int, prefill_chunks: int, prefill_tokens: int) -> None:
        self.step.add(seconds)
        self.decode_rows += decode_rows
        self.prefill_chunks += prefill_chunks
        self.prefill_tokens += prefill_tokens
        self.steps_with_prefill += bool(prefill_chunks)

    def snapshot(self, runner=None) -> dict:
        out = {
            "uptime_s": round(time.time() - self.started, 3),
            "restore_overlap": restore_overlap(),
            "graph_timing": graph_timing(),
            "step": self.step.asdict(),
            "schedule": self.schedule.asdict(),
            "launch": self.launch.asdict(),
            "drain": self.drain.asdict(),
            "steps_with_prefill": self.steps_with_prefill,
            "prefill_chunks": self.prefill_chunks,
            "prefill_tokens": self.prefill_tokens,
            "decode_rows": self.decode_rows,
            "restore": {
                **self.restore.asdict(),
                "pages": self.restore_pages,
                "ckpts": self.restore_ckpts,
                "overlapped": self.restore_overlapped,
                "conflicts": self.restore_conflicts,
            },
            "offload": {**self.offload.asdict(), "pages": self.offload_pages},
        }
        if runner is not None:
            settle = getattr(runner, "settle_timer", None)
            if settle is not None:
                out["settle"] = settle.asdict()  # waits for the calls in flight before a host-cache copy (all callers)
            # list() first: the engine thread may add a key while GET /v1/stats reads (a copy under the GIL is whole)
            gs = list(getattr(runner, "graph_seconds", {}).items())
            if gs:
                out["graphs"] = {"_".join(str(k) for k in key): t.asdict() for key, t in sorted(gs, key=str)}
            ps = list(getattr(runner, "piece_seconds", {}).items())
            if ps:
                out["pieces"] = {k: t.asdict() for k, t in sorted(ps)}
        return out

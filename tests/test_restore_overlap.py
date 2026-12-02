"""TRNRT_RESTORE_OVERLAP and the engine's wall-time counters (engine/perf.py).

A host-cache restore copies pages and a state checkpoint from host memory into fresh device rows. Without the flag the
runner first waits for every call in flight (ModelRunner._settle), so the device idles while the copy runs. With it, a
restore whose rows the step in flight does not touch skips that wait (Scheduler._overlap_ok); one whose rows it may
touch still waits. These tests pin:
- the decision (disjoint: skip; any shared page or row, no step in flight, no record, flag off: wait), and its counts;
- that the skip reaches every rank: the broadcast carries settle=False, and each rank's copy then makes no wait;
- that with the flag off every call and every broadcast is exactly what it was (no extra argument);
- what the engine records as a launched step's touched pages and rows;
- end to end on CPU: a restore admitted while another request's step is in flight, with the flag on, gives the same
  tokens and logprobs as with it off, and the overlap path really ran.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from trnrt.engine.host_cache import HostTier
from trnrt.engine.model_runner import ModelRunner
from trnrt.engine.perf import Perf, Timer, graph_timing, restore_overlap
from trnrt.engine.scheduler import Scheduler


class Moves:
    """A runner stand-in recording each host-cache call with its keyword arguments."""

    def __init__(self):
        self.log = []

    def kv_save(self, slot, page):
        self.log.append(("save", slot, page, {}))

    def kv_load(self, slot, page, **kw):
        self.log.append(("load", slot, page, kw))

    def kv_save_many(self, slots, pages, **kw):
        self.log.append(("save_many", tuple(slots), tuple(pages), kw))

    def kv_load_many(self, slots, pages, **kw):
        self.log.append(("load_many", tuple(slots), tuple(pages), kw))

    def kv_drop(self, slot):
        self.log.append(("drop", slot, None, {}))

    def state_save(self, slot, row):
        self.log.append(("state_save", slot, row, {}))

    def state_load(self, slot, row, **kw):
        self.log.append(("state_load", slot, row, kw))

    def state_drop(self, slot):
        self.log.append(("state_drop", slot, None, {}))


@pytest.mark.parametrize("batch", [False, True])
def test_the_host_cache_passes_settle_only_when_it_skips_the_wait(batch):
    mv = Moves()
    t = HostTier(mv, page_size=2, capacity_pages=4, capacity_ckpts=2, batch=batch)
    t.offload([1, 2, 3, 4], 0, [10, 11])
    t.load(t.lookup([1, 2, 3, 4], 0, 2), [20, 21])  # the default: as before, no keyword at all
    t.load(t.lookup([1, 2, 3, 4], 0, 2), [22, 23], settle=False)
    loads = [e for e in mv.log if e[0].startswith("load")]
    assert [e[3] for e in loads] == (
        [{}, {}, {"settle": False}, {"settle": False}] if not batch else [{}, {"settle": False}]
    )
    t.offload_ckpt([1, 2], 5)
    t.load_ckpt(0, 7)
    t.load_ckpt(0, 8, settle=False)
    assert [e[3] for e in mv.log if e[0] == "state_load"] == [{}, {"settle": False}]


def _sched(overlap=True, in_flight=True, touch=({1, 2, 3}, {7})):
    s = Scheduler.__new__(Scheduler)
    s.restore_overlap, s.in_flight, s.inflight_touch, s.perf = overlap, in_flight, touch, Perf()
    return s


def test_a_restore_skips_the_wait_only_when_the_step_in_flight_touches_none_of_its_rows():
    s = _sched()
    assert s._overlap_ok(pages=[4, 5]) and s._overlap_ok(rows=(8,))
    assert not s._overlap_ok(pages=[5, 3])  # page 3 is the step's
    assert not s._overlap_ok(rows=(7,))  # row 7 is the step's
    assert (s.perf.restore_overlapped, s.perf.restore_conflicts) == (2, 2)
    for off in (_sched(overlap=False), _sched(in_flight=False), _sched(touch=None)):
        assert not off._overlap_ok(pages=[9], rows=(9,))  # waits as before
        assert (off.perf.restore_overlapped, off.perf.restore_conflicts) == (0, 0)


class Spy:
    def __init__(self):
        self.settles = 0

    def __call__(self):
        self.settles += 1


def _rank(lps=2, pages=8, width=3):
    """A ModelRunner's copy state, enough for its unbound copy methods: two caches and one state pool."""
    caches = [torch.zeros(pages * lps, width), torch.zeros(pages * lps, width)]
    pool = torch.zeros(4, width)
    r = SimpleNamespace(
        lps=lps,
        _host_kv={},
        _host_ckpt={},
        _settle=Spy(),
        tp_send=None,
        _so=None,
        _paged_caches=lambda: caches,
        state=SimpleNamespace(pools=lambda: [pool]),
    )
    return r, caches, pool


@pytest.mark.parametrize("settle", [True, False])
def test_each_ranks_copy_waits_unless_told_not_to(settle):
    r, caches, pool = _rank()
    r._host_kv = {0: [torch.ones(2, 3), torch.ones(2, 3)], 1: [2 * torch.ones(2, 3), 2 * torch.ones(2, 3)]}
    r._host_ckpt = {0: [5 * torch.ones(3)]}
    extra = [] if settle else [False]
    ModelRunner._kv_load_many(r, [0, 1], [3, 4], *extra)
    ModelRunner._kv_load(r, 1, 6, *extra)
    ModelRunner._state_load(r, 0, 2, *extra)
    assert r._settle.settles == (3 if settle else 0)
    # the same bytes land in the same places either way
    assert caches[0][6:8].eq(1).all() and caches[0][8:10].eq(2).all() and caches[1][12:14].eq(2).all()
    assert pool[2].eq(5).all()


def test_the_broadcast_is_unchanged_unless_the_copy_skips_the_wait():
    sent = []
    r = SimpleNamespace(
        tp_send=sent.append,
        _so=None,
        _kv_load_many=lambda *a: None,
        _kv_load=lambda *a: None,
        _state_load=lambda *a: None,
    )
    ModelRunner.kv_load_many(r, [0, 1], [3, 4])
    ModelRunner.kv_load_many(r, [0, 1], [3, 4], settle=False)
    ModelRunner.kv_load(r, 0, 3)
    ModelRunner.kv_load(r, 0, 3, settle=False)
    ModelRunner.state_load(r, 0, 2)
    ModelRunner.state_load(r, 0, 2, settle=False)
    assert sent == [
        ("kv_load_many", None, [[0, 1], [3, 4]]),
        ("kv_load_many", None, [[0, 1], [3, 4], False]),
        ("kv_load", None, [0, 3]),
        ("kv_load", None, [0, 3, False]),
        ("state_load", None, [0, 2]),
        ("state_load", None, [0, 2, False]),
    ]


def test_a_worker_dispatches_the_new_argument():
    """ModelRunner.serve calls local[name](*host_args): each local copy takes the trailing settle."""
    import inspect

    for name in ("_kv_load", "_kv_load_many", "_kv_load_many_so", "_state_load"):
        params = inspect.signature(getattr(ModelRunner, name)).parameters
        assert "settle" in params and params["settle"].default is True, name


def test_the_engine_records_every_page_and_row_a_launched_step_touches():
    from trnrt.engine.engine import LLMEngine
    from trnrt.engine.scheduler import ScheduledSeq, StepPlan

    eng = LLMEngine.__new__(LLMEngine)
    held = {"a": [11], "b": [12, 13]}
    eng.runner = SimpleNamespace(state=SimpleNamespace(held_rows=lambda req: held.get(req.rid, [])))
    a, b = SimpleNamespace(rid="a", pages=[1, 2]), SimpleNamespace(rid="b", pages=[3])
    plan = StepPlan(
        decodes=[ScheduledSeq(a, 8, 1, True, save=21)], prefills=[ScheduledSeq(b, 0, 4, False, restore=22, mid=(2, 23))]
    )
    assert eng._touched(plan) == ({1, 2, 3}, {11, 12, 13, 21, 22, 23})


def test_the_flags_and_the_counters(monkeypatch):
    monkeypatch.delenv("TRNRT_RESTORE_OVERLAP", raising=False)
    monkeypatch.delenv("TRNRT_GRAPH_TIMING", raising=False)
    assert not restore_overlap() and graph_timing() == 0
    monkeypatch.setenv("TRNRT_RESTORE_OVERLAP", "1")
    monkeypatch.setenv("TRNRT_GRAPH_TIMING", "2")
    assert restore_overlap() and graph_timing() == 2
    p = Perf()
    p.on_step(0.5, 3, 1, 4096)
    with p.schedule.time():
        pass
    runner = SimpleNamespace(
        settle_timer=Timer(),
        graph_seconds={("prefill", 4096, 1024): Timer()},
        piece_seconds={"prefill.C4096.P1024.prep": Timer()},
    )
    snap = p.snapshot(runner)
    assert snap["step"]["n"] == 1 and snap["prefill_tokens"] == 4096 and snap["steps_with_prefill"] == 1
    assert snap["restore_overlap"] and "prefill_4096_1024" in snap["graphs"] and "settle" in snap
    assert list(snap["pieces"]) == ["prefill.C4096.P1024.prep"]


# -- end to end on CPU (tests/test_glm5_next.py's small GLM-5.3-Flash) ---------------------------------------------------

B = 40
PS = 4


@pytest.fixture(scope="module")
def glm(tmp_path_factory):
    pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from tests.test_glm5_next import build

    path = tmp_path_factory.mktemp("glm5_next_restore_overlap")
    hf = build(str(path), seed=1, index_topk=16)
    return str(path), hf.config.text_config.vocab_size


def _run(path, vocab, overlap: bool, monkeypatch):
    """Request 1 leaves its checkpoint at B; everything goes to the host cache; then a decoy (B + 4 tokens, its first
    chunk takes the whole step budget) and request 2 arrive together, so request 2 is admitted, and restored, while the
    decoy's first chunk is in flight."""
    from tests.test_glm5_next import engine
    from trnrt.engine.request import SamplingParams

    if overlap:
        monkeypatch.setenv("TRNRT_RESTORE_OVERLAP", "1")
    else:
        monkeypatch.delenv("TRNRT_RESTORE_OVERLAP", raising=False)
    g = torch.Generator().manual_seed(77)
    pre = torch.randint(0, vocab, (B,), generator=g).tolist()
    first = pre + torch.randint(0, vocab, (3,), generator=g).tolist()
    second = pre + torch.randint(0, vocab, (4,), generator=g).tolist()
    decoy = torch.randint(0, vocab, (B + 4,), generator=g).tolist()
    eng = engine(path, max_prefill_tokens=B, max_model_len=128, host_cache_gb=0.05)
    try:
        sp = SamplingParams(max_new_tokens=6, ignore_eos=True, logprobs=1)
        eng.generate([first], sp)
        eng.radix.evict(eng.radix.total_pages())
        _, req = eng.generate([decoy, second], sp)
        perf = eng.perf.snapshot(eng.runner)
        return list(req.output_ids), [x[0] for x in req.logprobs], perf, eng.host_tier.ckpts_restored
    finally:
        eng.close()


def test_a_restore_overlapped_with_a_step_in_flight_gives_the_same_output(glm, monkeypatch):
    path, vocab = glm
    on = _run(path, vocab, True, monkeypatch)
    off = _run(path, vocab, False, monkeypatch)
    assert on[3] == 1 and off[3] == 1, "request 2 should restore its checkpoint from the host cache"
    assert on[0] == off[0] and on[1] == off[1]
    r_on, r_off = on[2]["restore"], off[2]["restore"]
    print(f"\n  overlap on: {r_on}\n  overlap off: {r_off}")
    assert r_on["overlapped"] >= 1 and r_on["n"] >= 1 and r_on["pages"] == B // PS
    assert r_off["overlapped"] == 0 and r_off["conflicts"] == 0 and r_off["pages"] == B // PS

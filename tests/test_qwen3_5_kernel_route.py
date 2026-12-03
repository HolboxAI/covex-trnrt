"""The opt-in NKI route of Gated DeltaNet's chunk forms (trnrt.models.gdn, TRNRT_QWEN_GDN_KERNEL=1), checked on the host.

- delta_rule.emulate, the kernel's own arithmetic in fp32 torch, equals gdn.chunk_scan on Gated DeltaNet shaped inputs: 2-D
  decay [T, H], 128-dim heads, 3 heads, T = 300 (not a multiple of 128), a nonzero initial state; the output and the
  final state agree within EMULATE_TOL (max abs error, fp32; outputs are of order 1).
- The gate is off by default and stays off on the CPU even with the variable set.
The route itself has not been run on a device.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from trnrt.models import gdn
from trnrt.models.config import LinearSpec

EMULATE_TOL = 2e-4
SPEC = LinearSpec("gdn", 1, 3, 128, 128, 4, "silu")


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


def inputs(T=300, H=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(T, H, 128, generator=g), dim=-1) * 128**-0.5
    k = torch.nn.functional.normalize(torch.randn(T, H, 128, generator=g), dim=-1)
    v = torch.randn(T, H, 128, generator=g) * 20
    decay = -torch.rand(T, H, generator=g) * 2.0
    beta = torch.rand(T, H, generator=g)
    S0 = torch.randn(H, 128, 128, generator=g) * 0.1
    return q, k, v, decay, beta, S0


def test_kernel_arithmetic_equals_the_gdn_chunk_scan():
    from trnrt.kernels import delta_rule

    q, k, v, g, beta, S0 = inputs()
    o_ref, S_ref = gdn.chunk_scan(q, k, v, g, beta, S0)
    o, S = delta_rule.emulate(q, k, v, g, beta, S0)
    assert o.shape == o_ref.shape == (300, 3, 128) and S.shape == (3, 128, 128)
    assert (o - o_ref).abs().max().item() < EMULATE_TOL
    assert (S - S_ref).abs().max().item() < EMULATE_TOL


def test_the_gate_is_off_by_default_and_off_on_the_cpu(monkeypatch):
    x = torch.zeros(4, 8)
    monkeypatch.delenv("TRNRT_QWEN_GDN_KERNEL", raising=False)
    try:
        assert importlib.reload(gdn).GDN_KERNEL is False
        assert gdn.kernel_takes(SPEC, x) is False
        monkeypatch.setenv("TRNRT_QWEN_GDN_KERNEL", "1")
        assert importlib.reload(gdn).GDN_KERNEL is True
        assert gdn.kernel_takes(SPEC, x) is False  # set, but x is on the CPU
        assert gdn.kernel_takes(SPEC, torch.zeros(4, 8, device="meta")) is True  # set, off the CPU, 128-dim heads
        assert gdn.kernel_takes(LinearSpec("gdn", 1, 3, 64, 128, 4), torch.zeros(4, 8, device="meta")) is False
    finally:
        monkeypatch.undo()  # the environment as the suite had it, then the module as that environment makes it
        importlib.reload(gdn)

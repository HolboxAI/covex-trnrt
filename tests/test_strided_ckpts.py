"""Unit tests for RadixCache.preserve_strided_ckpts (TRNRT_PRESERVE_STRIDED_CKPTS)."""

from __future__ import annotations

import pytest

from trnrt.engine.kv_pool import PagePool
from trnrt.engine.radix_cache import STRIDED_ENV, RadixCache

PS = 4


def _build_chain(rc: RadixCache, pool: PagePool) -> list[int]:
    ids = list(range(32))
    rc.insert(ids, pool.alloc(8))
    for i, n_pages in enumerate((2, 4, 6, 8)):
        assert rc.attach_checkpoint(ids, n_pages=n_pages, row=10 + i)
    return ids


def test_default_stock_drops_all_dominated_checkpoints(monkeypatch):
    monkeypatch.delenv(STRIDED_ENV, raising=False)
    pool = PagePool(16)
    rc = RadixCache(pool, PS)
    freed_rows: list[int] = []
    rc.free_ckpt = freed_rows.append
    ids = _build_chain(rc, pool)
    leaf = rc.match_prefix(ids).node

    freed = rc.free_dominated(leaf)
    assert freed == 3
    assert rc.num_strided_kept == 0
    assert sorted(freed_rows) == [10, 11, 12]


def test_explicit_stride_keeps_checkpoints_along_long_path(monkeypatch):
    monkeypatch.delenv(STRIDED_ENV, raising=False)
    pool = PagePool(16)
    rc = RadixCache(pool, PS, preserve_strided_ckpts=16)
    freed_rows: list[int] = []
    rc.free_ckpt = freed_rows.append
    ids = _build_chain(rc, pool)
    leaf = rc.match_prefix(ids).node

    freed = rc.free_dominated(leaf)
    assert freed == 2
    assert rc.num_strided_kept == 1
    assert sorted(freed_rows) == [10, 12]
    res, _ = rc.match_checkpoint(ids[: 5 * PS])
    assert res.node.ckpt == 11


def test_env_var_configures_stride_and_rejects_negative(monkeypatch):
    monkeypatch.setenv(STRIDED_ENV, "8192")
    rc = RadixCache(PagePool(16), PS)
    assert rc.preserve_strided_ckpts == 8192

    with pytest.raises(ValueError, match="non-negative"):
        RadixCache(PagePool(16), PS, preserve_strided_ckpts=-1)

"""The engine configuration: shapes, pools and buckets. The model configuration is models/config.py."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .models.config import AttnSpec, LinearSpec, ModelConfig  # noqa: F401  (re-exported)


def _geo_ladder(lo: int, hi: int, ratio: float = 1.5) -> tuple[int, ...]:
    """lo, ~lo*ratio, ... hi, as distinct ints. With ratio 1.5 a step reads at most 1.5x the
    KV its longest sequence needs (a power-of-two ladder allows 2x)."""
    out, b = [], float(lo)
    while round(b) < hi:
        out.append(int(round(b)))
        b *= ratio
    out.append(hi)
    return tuple(sorted(set(out)))


def _pow2_ladder(lo: int, hi: int) -> tuple[int, ...]:
    out, b = [], lo
    while b < hi:
        out.append(b)
        b *= 2
    out.append(hi)
    return tuple(sorted(set(out)))


@dataclass
class EngineConfig:
    """One engine: a model on `tp` ranks, its KV / state pools, and the static shapes its graphs are compiled at.

    The engine always runs the served configuration: overlap scheduling, piecewise layer graphs with each decode call
    compiled whole, the radix prefix cache with state checkpoints for the linear-attention layers (at every page
    boundary in decode, inside prefill chunks, and at a finished request's end), and FCFS scheduling with reserve
    admission. Only the shapes and sizes below vary, with the decode kernel routes' row caps (graph structure, like
    the shapes) and the admission cap max_running (host only)."""
    model_path: str
    # With a Hugging Face repo id as model_path: the commit (or branch, tag) to download (None: the default branch).
    model_revision: str | None = None
    device: str = "cpu"  # "cpu" or "neuron"
    dtype: torch.dtype = torch.bfloat16
    # "auto" stores KV in the model dtype; "fp8" in float8 e4m3 (--kv-cache-dtype fp8), 1 byte/value, halving the KV
    # bytes every decode step reads.
    kv_cache_dtype: str = "auto"
    page_size: int = 32
    num_pages: int | None = None  # derived from kv_cache_gb when None
    kv_cache_gb: float = 4.0  # per rank
    max_num_seqs: int = 8
    max_model_len: int = 4096
    max_prefill_tokens: int = 512  # prefill tokens per step (chunk budget)
    sampling_candidates: int = 64  # top-k candidate set the on-device sampler draws from
    # Static-shape buckets. None derives power-of-two ladders from the limits above.
    decode_batch_buckets: tuple[int, ...] | None = None
    prefill_token_buckets: tuple[int, ...] | None = None
    page_buckets: tuple[int, ...] | None = None
    # The page buckets of prefill calls, apart from decode's: such a call takes the smallest rung covering its context.
    # Under context-parallel DSA the long path's selection scans every pool of the bucket, so a short prefill in a large
    # bucket pays for keys it never reads. Each rung is one more set of prefill graphs. The largest rung must be
    # page_buckets' largest. None: page_buckets.
    prefill_page_buckets: tuple[int, ...] | None = None
    # The smaller prefill page buckets only for calls of at least this many rows (a prefill bucket of n or more);
    # smaller calls take the largest page bucket, so their graphs are not duplicated. 0: every prefill call takes every
    # prefill page bucket.
    prefill_page_min_rows: int = 0
    seed: int = 0
    # Reserve admission (engine/scheduler.py): a request is admitted only when the free and evictable pages cover its
    # whole prompt and the pages the running requests still need (their prompts plus up to this many decode tokens
    # each). A KV-short pool then runs fewer requests instead of admitting prompts it must later preempt.
    admission_decode_tokens: int = 256
    # Host memory under the radix cache, GiB per rank (engine/host_cache.py): half for state checkpoints, the rest for
    # KV pages. 0: off.
    host_cache_gb: float = 0.0
    # Rows of the state pool kept for state checkpoints (None: 2 x max_num_seqs).
    state_checkpoints: int | None = None
    tp: int = 1  # tensor-parallel ranks, one process and one logical NeuronCore each
    tp_core_base: int = 0  # first logical NeuronCore of this engine (a second engine on the host offsets it)
    # Selected-expert MoE: "nki" (trnrt/kernels) or "xla" (the gather in DecoderForCausalLM._moe). None: "nki" on a
    # NeuronCore and in a capture of one (device "meta"), the served path; "xla" on CPU, where NKI kernels do not run.
    moe_kernel: str | None = None
    # Layers per piecewise graph, MoE layers included, for decode and for prefill chunks.
    piecewise_moe_group: int = 12
    piecewise_prefill_moe_group: int = 12
    num_layers: int | None = None  # debugging: run only the first n layers of the checkpoint
    # At most this many requests running at once, the rest waiting in arrival order (None: max_num_seqs). Host only: no
    # graph or cache key changes, since max_num_seqs is the graph shape (the state pool's rows) and the decode buckets
    # are compiled whatever runs. A deployment that wants fewer concurrent requests than its compiled seats caps them
    # here.
    max_running: int | None = None
    # The decode kernel routes' row caps (engine.build_shard sets them on every rank before the shard is built, so the
    # ranks of an engine and of a capture trace the same routes). Each one decides which graph a decode step of a given
    # row count traces, so a change needs a new capture. The defaults here are the model modules' own import-time caps,
    # for decode steps of up to 8 rows (--preset batch8); the command line's defaults, the served configuration
    # (trnrt/__main__.py), raise them for steps of up to 12 rows: 12, 16, 17 and 8.
    # - kda_shell_max_rows (models/hybrid.py KDA_SHELL_MAXB): a KDA layer's decode attention block runs as the KDA
    #   shell's kernel at most this many rows, the XLA half above.
    # - dsa_layer_max_rows (models/mla.py LAYER_MK_MAXB): a DSA layer's decode attention block and FFN half run as the
    #   fused layer's one call at most this many rows.
    # - ffn_half_below (models/hybrid.py MOE_HALF_BELOW): a decode FFN block runs as the FFN half's one call below this
    #   many rows.
    # - dsa_index_rows (models/mla.py CP_INDEX_ROWS): context-parallel DSA indexer scores of a call of more rows than
    #   this run as one kernel call per this many rows (0: one call).
    kda_shell_max_rows: int = 8
    dsa_layer_max_rows: int = 8
    ffn_half_below: int = 16
    dsa_index_rows: int = 0
    # - dense_half_skip_rows (kernels/dense_half.py SKIP_T): the decode row counts a dense MLP layer runs as the XLA graph
    #   instead of the dense half's kernel.
    dense_half_skip_rows: tuple[int, ...] = (2,)
    # - sp_gather (kernels/sp_gather.py): the sequence-parallel stream's all-gather of a decode block's output as the "xla"
    #   collective or the "nki" kernel; sp_gather_tp_experts: the kernel gathers over the tensor-parallel group the experts
    #   run in.
    # - dsa_sel2g (kernels/dsa_satwf.py): the DSA layer's two-stage selection in one kernel (the page ladder with a
    #   3072-page rung needs it).
    sp_gather: str = "xla"
    sp_gather_tp_experts: bool = False
    dsa_sel2g: bool = False
    # Speculative decoding (engine/spec_async.py): the model's own MTP layer drafts spec_k tokens a step, the target
    # verifies them in the next step's call, and the accepted count, the newest token, the positions and the drafts stay
    # on the device, so a step is scheduled before the previous one is read back. None: plain decoding.
    spec_method: str | None = None
    spec_k: int = 2  # drafts per step: a verify call is 1 + spec_k rows a sequence
    # Benchmark mode (engine/spec_synth.py): the accepted draft count of every verify is drawn from a schedule whose mean
    # acceptance length (1 + the accepted drafts a step) is this value, in [1, spec_k + 1], instead of the draft head's
    # own. Verification stays real; accepted positions still take their drafts. For comparing serving throughput at a
    # published acceptance length, not for quality. The command line reads TRNRT_SPEC_SYNTH_AL when --spec-synth-al is absent.
    spec_synth_al: float | None = None
    # Dynamic speculation: no drafts above a batch size, with hysteresis, so a batch hovering at the threshold does not flip
    # every step. At most this many decoding requests speculate unless one needs host inputs (a mask or penalties); above
    # it, every decode step is the plain graph (0: always speculate). Once plain, speculation returns when at most
    # spec_max_batch - spec_hysteresis requests decode. A flip drains the step in flight.
    spec_max_batch: int = 0
    spec_hysteresis: int = 1
    # With dynamic speculation, the decode buckets each step family is warmed and picked at: the verify family (verify,
    # the speculative board graphs, the draft pass) only at buckets of at most spec_bucket_max, the plain decode only at
    # buckets of at least plain_bucket_min (a smaller batch is padded up). 0: every bucket.
    spec_bucket_max: int = 0
    plain_bucket_min: int = 0
    # The page buckets of every graph the MTP layer or a verify runs in (None: page_buckets). Its largest is theirs.
    spec_page_buckets: tuple[int, ...] | None = None
    # The MTP pass over a prefill chunk fills the draft layer's KV: in calls of at most this many rows (None: one call
    # of the chunk's bucket), taking the main layers' prefill form from mtp_chunk_q rows on (0: never), and, with
    # mtp_kv_only, a window that holds no row of the last position writes only the draft layer's KV.
    mtp_fill_rows: int | None = None
    mtp_chunk_q: int = 0
    mtp_kv_only: bool = False
    # A plain decode step (dynamic speculation) writes the draft layer's KV for its rows, as a speculative step's draft
    # pass does, so a request that returns to speculation finds no holes in it.
    dyn_mtp_kv: bool = False
    # The recurrent-state pool sized apart from max_num_seqs: state_seats seats (None: max_num_seqs), of which
    # state_spec_seats hold 1 + spec_k rows each (the ones that speculate) and the rest one row (None: all of them).
    state_seats: int | None = None
    state_spec_seats: int | None = None
    # Graph variants with host inputs (engine/host_inputs.py), off by default: with them off every graph is the one an
    # engine without them compiles. structured_outputs: decode and prefill-post graphs that take a token mask (guided
    # decoding, thinking budgets, min_tokens); penalties: graphs that take penalty inputs at each of penalty_buckets'
    # distinct-token counts, the vocabulary size always added as the last.
    structured_outputs: bool = False
    penalties: bool = False
    penalty_buckets: tuple[int, ...] = (1024, 16384)
    # -- KDA, mHC and FFN-half routes (engine.set_decode_routes copies each into the module that reads it at trace) --
    # - kda_shell (models/hybrid.py KDA_SHELL): a KDA layer's decode attention block may run as the KDA shell's kernel
    #   (kernels/kda_shell.py; its packed blobs exist only then), up to kda_shell_max_rows rows and for verifies. Off,
    #   every KDA decode step runs linear_attn's decode form (kernels/kda_decode.py): the shell's per-row recurrence
    #   (~8.5-10.5 us a row per layer) costs more than the decode kernel at 8 rows a step and up.
    kda_shell: bool = True
    # - mhc_seam (models/hybrid.py MHC_SEAM): a decode layer that takes the FFN half without the KDA shell and without
    #   the fused DSA layer runs the previous layer's FFN mix and its own attention pre as one kernel call
    #   (kernels/mhc_seam.py, rows split over the LNC pair), its fn re-laid at load as a decode-only copy.
    mhc_seam: bool = False
    # - shell_mix_row_split (kernels/shell.py MIX_ROW_SPLIT): the stream mix inside the decode kernels (the FFN half's,
    #   the dense half's and the KDA shell's mix_in) with its rows split over the LNC pair, each program mixing its half
    #   and reading the other's back from the kernel's output; exact.
    shell_mix_row_split: bool = False
    # - state_ckpt_mid_export (models/linear_attn.py MID_EXPORT): a prefill chunk with an in-chunk state checkpoint takes
    #   the checkpoint's state from the main delta-rule scan (its chunk-end states, and one 128-row call when the
    #   checkpoint is not on a 128-row boundary) instead of a second, masked scan over the whole chunk; bitwise on trn2.
    state_ckpt_mid_export: bool = False
    # -- host area: the decode families, the host cache's moves and the page pool's order -------------------------------
    # plain_decode False: no plain decode bucket at all, so no plain decode graph is warmed or compiled. Only where no plain
    # decode can launch (model_runner.plain_none_refusal): MTP speculation always on, spec_max_batch covering the largest
    # decode bucket and the running cap, and no state_spec_seats. Graph set: a change needs a new capture.
    plain_decode: bool = True
    # The share of host_cache_gb given to recurrent-state checkpoints; the rest holds KV pages. Host only.
    host_cache_ckpt_frac: float = 0.5
    # A restore's pages and an eviction's pages in one broadcast each, every cache copied once per run of consecutive
    # device pages (engine/host_cache.py), instead of one broadcast and one copy per cache per page. Host only.
    host_cache_batch: bool = False
    # The ranks that hold identical bytes under context-parallel DSA (one CP index in each row group) keep one shared copy
    # of a page in host memory instead of one each (engine/host_arena.py): the same host_cache_gb holds as many times
    # the pages as there are row groups. Needs host_cache_batch; without row groups the host cache stays write-through.
    # Host only.
    host_cache_save_once: bool = False
    # Every page pool hands out the lowest free page ids in ascending order, so a request's pages, and the pages an
    # eviction frees, form few runs for the batched host-cache copies. Host only (page ids are values, not shapes).
    pool_ascending: bool = False
    # -- the DSA layers' routes (the dsa area's block; engine.set_decode_routes copies each into the module that reads it
    # when a graph is traced, so each is graph structure: a change needs a new capture) --
    # - dsa_topk_rowsplit_big (kernels/dsa_topk.py ROWSPLIT_BIG): a prefill chunk's one-tile selections of at least 64
    #   rows split over the two LNC programs, as the decode calls' are.
    dsa_topk_rowsplit_big: bool = False
    # - dsa_cp_fail_trip (models/mla.py CP_FAIL_TRIP): a prefill chunk's failed-row merge (the rows whose local top-K
    #   certificate failed) runs its selections only when some row failed (kernels/dsa_topk_t.py).
    dsa_cp_fail_trip: bool = False
    # - dsa_cp_fail_attn_trip (models/mla.py CP_FAIL_ATTN_TRIP): its failed rows' attention runs the live (failed)
    #   entries only, so it runs no row when none failed.
    dsa_cp_fail_attn_trip: bool = False
    # - dsa_slots_pipe_rows (kernels/dsa_slots_n_p.py PIPE_ROWS): a prefill chunk's main rows' slot attention with its
    #   rows software-pipelined, this many rows a device-loop iteration (0: the split kernel's call).
    dsa_slots_pipe_rows: int = 0
    # - sp_gather_direct (kernels/sp_gather.py DIRECT, with sp_gather "nki"): the sequence-parallel gather written straight
    #   into the kernel's output, no copy-out.
    sp_gather_direct: bool = False
    # - dsa_drop_unread_o_dec (models/mla.py ODEC_DROP): the main DSA layers keep no model-dtype o_proj copy beside the
    #   fused layer calls' pre-tiled one (no graph reads it when every decode step runs the fused call): HBM only.
    dsa_drop_unread_o_dec: bool = False
    # - dsa_row_classes (kernels/dsa_sel2gc.py LAYOUTS): static row classes, "B:NxG+NxG..,B:.." (e.g.
    #   "24:6x24+6x8+12x4"): a plain decode batch of B rows at the page bucket of its widest class (128 G pages) scores
    #   each slot over its own class's first 128 G pages only. The runner orders the batch into the slots, longest rows
    #   first, and sends a batch that does not fit to the next page bucket. "": no classes.
    # - dsa_row_classes_cw (kernels/dsa_sel2gc.py CW): the classed selection builds each row's candidate bias from nloc
    #   in the kernel instead of reading an XLA-built [B, P] mask.
    # - dsa_rowsplit_layout (kernels/dsa_satwfcga.py W_LAYOUTS): form W, "B:naxqa+nbxqb[,B:..]" a row group's two runs
    #   of slots: a classed call's selection over this rank's row group's rows only, its lists gathered over the world.
    #   Every classed batch size needs one.
    dsa_row_classes: str = ""
    dsa_row_classes_cw: bool = False
    dsa_rowsplit_layout: str = ""
    # -- COVEX opt-in Priority 1/2 routes (default off/128/3, preserving upstream 8b1a3b0 bit-for-bit) --
    dsa_cp_local_f: int = 128
    ffn_half_dedupe_from: int = 0
    ffn_half_dedupe_lanes: int = 0
    ffn_half_dedupe_rsplit: int = 0
    kda_shell_verify_max_q: int = 3
    kda_whole_layer: bool = False
    kda_whole_cc_sbuf: bool = False
    cc_opt_level: int = 2

    def _check_dsa_routes(self) -> None:
        """The DSA block's checks (__post_init__ runs them last)."""
        if self.dsa_slots_pipe_rows < 0 or self.dsa_slots_pipe_rows % 2:
            raise ValueError(f"dsa_slots_pipe_rows={self.dsa_slots_pipe_rows}: 0 (off) or an even row count (each "
                             f"LNC program a half)")
        if self.sp_gather_direct and self.sp_gather != "nki":
            raise ValueError("sp_gather_direct needs sp_gather 'nki' (the kernel's gather)")
        if not self.dsa_row_classes:
            if self.dsa_row_classes_cw or self.dsa_rowsplit_layout:
                raise ValueError("dsa_row_classes_cw and dsa_rowsplit_layout need dsa_row_classes")
            return
        from .kernels import dsa_satwfcga, dsa_sel2gc  # (at construction: no import cycle with this module)

        lay = dsa_sel2gc.parse(self.dsa_row_classes)
        if not lay:  # e.g. "," or " ": set_layouts would install no classes, so the route would be off without a word
            raise ValueError(f"dsa_row_classes {self.dsa_row_classes!r} holds no layout (\"\" turns the classes off)")
        dsa_sel2gc._rc_ints(lay)  # the kernel's form: at most 2 batch sizes of at most 4 runs
        w = dsa_satwfcga.parse_w(self.dsa_rowsplit_layout)
        if set(w) != set(lay):
            raise ValueError(f"dsa_rowsplit_layout {self.dsa_rowsplit_layout!r} must cover every classed batch size "
                             f"{sorted(lay)} (the classed selection is served in form W only)")
        dsa_satwfcga.check_layouts(w, lay)
        if self.spec_method is not None:
            raise ValueError("dsa_row_classes: speculative decoding's verify and MTP calls would skip the runner's slot "
                             "order; the latency build (--preset latency) is the speculative one")
        buckets, pages = self.resolved_decode_batch_buckets(), self.resolved_page_buckets()
        for B, ngs in sorted(lay.items()):
            P = 128 * max(ngs)
            if B not in buckets:
                raise ValueError(f"dsa_row_classes: B {B} is not a decode bucket {buckets}")
            if P not in pages or P == max(pages):
                raise ValueError(f"dsa_row_classes: B {B}'s page bucket {P} must be a page bucket below the largest "
                                 f"{pages} (the runner's fallback for a batch that does not fit)")
    # -- end of the DSA block

    def __post_init__(self):
        if self.max_running is not None and self.max_running < 1:
            raise ValueError(f"max_running={self.max_running}: at least 1, or None (max_num_seqs)")
        for name in ("kda_shell_max_rows", "dsa_layer_max_rows", "ffn_half_below"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name}={getattr(self, name)}: at least 1")
        if self.dsa_index_rows < 0:
            raise ValueError(f"dsa_index_rows={self.dsa_index_rows}: 0 (one call) or more")
        if self.dsa_cp_local_f < 0:
            raise ValueError(f"dsa_cp_local_f={self.dsa_cp_local_f}: 0 (exact) or more")
        if self.ffn_half_dedupe_from < 0:
            raise ValueError(f"ffn_half_dedupe_from={self.ffn_half_dedupe_from}: 0 (off) or more")
        if self.ffn_half_dedupe_lanes not in (0, 1, 2, 4, 8, 16):
            raise ValueError(f"ffn_half_dedupe_lanes={self.ffn_half_dedupe_lanes}: 0 (auto) or in (1, 2, 4, 8, 16)")
        if self.ffn_half_dedupe_rsplit not in (0, 1, 2):
            raise ValueError(f"ffn_half_dedupe_rsplit={self.ffn_half_dedupe_rsplit}: in (0, 1, 2)")
        if self.kda_shell_verify_max_q < 1:
            raise ValueError(f"kda_shell_verify_max_q={self.kda_shell_verify_max_q}: at least 1")
        if self.cc_opt_level not in (2, 3):
            raise ValueError(f"cc_opt_level={self.cc_opt_level}: in (2, 3)")
        if self.sp_gather not in ("xla", "nki"):
            raise ValueError(f"sp_gather={self.sp_gather!r}: 'xla' or 'nki'")
        if self.spec_method not in (None, "mtp"):
            raise ValueError(f"spec_method={self.spec_method!r}: only 'mtp' (or None) is served")
        if self.spec_method is None:
            if self.spec_synth_al is not None:
                raise ValueError("spec_synth_al (--spec-synth-al, or TRNRT_SPEC_SYNTH_AL) needs spec_method 'mtp'")
            for name in ("spec_page_buckets", "mtp_fill_rows", "state_spec_seats"):
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} needs spec_method 'mtp'")
            for name in ("spec_max_batch", "spec_bucket_max", "plain_bucket_min", "mtp_chunk_q", "mtp_kv_only",
                         "dyn_mtp_kv"):
                if getattr(self, name):
                    raise ValueError(f"{name} needs spec_method 'mtp'")
            if not self.plain_decode:
                raise ValueError("plain_decode False (no plain decode graphs) needs spec_method 'mtp'")
        else:
            if self.spec_k < 1:
                raise ValueError(f"spec_k={self.spec_k}: at least 1")
            if self.page_size & (self.page_size - 1):
                raise ValueError(f"speculative decoding needs a power-of-two page size, not {self.page_size}")
            if self.spec_synth_al is not None and not 1.0 <= self.spec_synth_al <= self.spec_k + 1:
                raise ValueError(f"spec_synth_al={self.spec_synth_al}: in [1, spec_k + 1] = [1, {self.spec_k + 1}]")
            if self.spec_max_batch < 0 or self.spec_hysteresis < 0:
                raise ValueError("spec_max_batch and spec_hysteresis: 0 or more")
            if (self.spec_bucket_max or self.plain_bucket_min) and not self.spec_max_batch:
                raise ValueError("spec_bucket_max and plain_bucket_min need spec_max_batch (dynamic speculation)")
            if self.state_spec_seats is not None and not self.spec_max_batch:
                raise ValueError("state_spec_seats needs spec_max_batch (dynamic speculation)")
            if self.dyn_mtp_kv and not self.spec_max_batch:
                raise ValueError("dyn_mtp_kv needs spec_max_batch (dynamic speculation)")
            if self.mtp_kv_only and not self.mtp_chunk_q:
                raise ValueError("mtp_kv_only needs mtp_chunk_q (the chunk form of the draft layer's windows)")
            if self.mtp_fill_rows is not None and self.mtp_fill_rows < 1:
                raise ValueError(f"mtp_fill_rows={self.mtp_fill_rows}: a positive row count, or None")
        if self.state_seats is not None:
            cap = self.max_running or self.max_num_seqs
            if self.state_seats < cap:
                raise ValueError(
                    f"state_seats={self.state_seats} is below the running cap {cap} (max_running, else max_num_seqs): "
                    f"a running request must hold its state rows")
            if self.state_seats > self.max_num_seqs:
                raise ValueError(f"state_seats={self.state_seats} above max_num_seqs={self.max_num_seqs}")
        if not 0.0 < self.host_cache_ckpt_frac < 1.0:
            raise ValueError(f"host_cache_ckpt_frac={self.host_cache_ckpt_frac}: in (0, 1)")
        if self.host_cache_save_once and not self.host_cache_batch:
            raise ValueError("host_cache_save_once needs host_cache_batch (the shared arenas move pages in batches)")
        if self.state_spec_seats is not None and not self.spec_max_batch <= self.state_spec_seats <= (
                self.state_seats or self.max_num_seqs):
            raise ValueError(
                f"state_spec_seats={self.state_spec_seats} must cover spec_max_batch {self.spec_max_batch} and fit the "
                f"{self.state_seats or self.max_num_seqs} seats")
        if (self.structured_outputs or self.penalties) and self.spec_method and not self.spec_max_batch:
            raise ValueError(
                "structured_outputs and penalties need plain decode steps, and speculation at every batch size "
                "(spec_method without spec_max_batch) has none: its verify graph takes no token mask or penalties")
        if any(m < 1 for m in self.penalty_buckets):
            raise ValueError(f"penalty_buckets={self.penalty_buckets}: positive distinct-token counts")
        if (self.structured_outputs or self.penalties) and not self.plain_decode:
            raise ValueError("structured_outputs and penalties need plain decode steps, and plain_decode False (the latency "
                             "build) has no plain decode graph: a request with a mask or penalties is stepped plain")
        self._check_dsa_routes()  # the DSA block's checks

    def resolved_moe_kernel(self) -> str:
        return self.moe_kernel or ("nki" if self.device in ("neuron", "meta") else "xla")

    @property
    def max_pages_per_seq(self) -> int:
        return -(-self.max_model_len // self.page_size)

    def resolved_decode_batch_buckets(self) -> tuple[int, ...]:
        return self.decode_batch_buckets or _pow2_ladder(1, self.max_num_seqs)

    def resolved_prefill_token_buckets(self) -> tuple[int, ...]:
        n = self.max_prefill_tokens
        return self.prefill_token_buckets or _pow2_ladder(min(32, n), n)

    def resolved_page_buckets(self) -> tuple[int, ...]:
        return self.page_buckets or _geo_ladder(min(4, self.max_pages_per_seq), self.max_pages_per_seq)

    def resolved_prefill_page_buckets(self) -> tuple[int, ...]:
        """prefill_page_buckets sorted, or the page buckets. Its largest is theirs: every context has a rung, and DSA's
        selection scratch is sized by the largest page bucket."""
        pages = self.resolved_page_buckets()
        if not self.prefill_page_buckets:
            return pages
        rungs = tuple(sorted(set(self.prefill_page_buckets)))
        if rungs[0] < 1 or rungs[-1] != max(pages):
            raise ValueError(f"prefill_page_buckets={self.prefill_page_buckets}: positive, the largest the page "
                             f"buckets' largest ({max(pages)})")
        return rungs


def prefill_pages(rungs: tuple[int, ...], min_rows: int, rows: int) -> tuple[int, ...]:
    """The page buckets a prefill (or mixed) call of a prefill bucket of `rows` rows may take: every one of `rungs`
    (ascending) from min_rows rows on (EngineConfig.prefill_page_min_rows; 0: always), else only the largest."""
    return rungs if not min_rows or rows >= min_rows else rungs[-1:]


def pick_bucket(n: int, ladder: tuple[int, ...]) -> int:
    for b in ladder:
        if b >= n:
            return b
    raise ValueError(f"{n} exceeds the largest bucket {ladder[-1]}")

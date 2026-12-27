# Upstream review, December 2026: Strata v0.2.33 to v0.2.44, Project Maya v1.1.36 to v1.2.44

The triage of 2026-12-27 (read-only, one review per component), and what is taken. Each item is ported by hand,
measured on its own and checked off here; design/upstream.md's "Last reviewed" table gets the result. New models
(DeepSeek-V4.1-Flash-1214, Hy4.1-Flash, Glimmer) are not part of this round.

## engine-q4 (whole copy)

Refresh to v0.2.44: the same build (the main `strata` target at `q4_lite`, the same CMake options, flags and
conversion tools); `backends/` is new and needed; `src/dsv41`, `src/glimmer`, `src/nemochonk` are left out with the
other models' folders; `tools/qwen4_mtp_rt.py` from v0.2.44 (Q8 MTP experts quantized). `--batch N` slots were already
in the v0.2.33 copy (with CPU experts too); upstream's faster batched path (KQP, W=128) is opt-in and not taken now.
To check: KL and speed against the v0.2.33 copy on the RTX 4070 Ti, `"parallel": 4`; setup to offer `--parallel` for
Qwen4 on a PC (with upstream's slot-fit care: 0961b42f8's hints, 99d1d05e3).

## src/inkling2 (whole copy, with MoMoE's edits)

MoMoE's copy is not untouched: `momoe_overlay/` (newer shared headers), picture prefix reuse (94bc4c822; upstream now
has its own, 948cfa537), prompt-attention buffers made at load (b8b6a6aad; upstream has none: without it 16K prompts
on the 4070 Ti fall from ~350 to 88 tok/s), the compression flag. Upstream's v0.2.44 Inkling needs ~15 shared headers
newer than MoMoE's top level (4 missing). Options: build it inside the refreshed engine-q4 tree (which has them), or
widen the overlay. Fixes of note: 678076f33 (split refusal), the hybrid cold-lane probe fixes, b2496f1d3 (Metal
sliding-window K/V ring overwritten in chunked prefill). Server: 9561089d7 (`ckpt_position` with effort_position end
and 2+ slots), 7f7c310e9 (layer_split as per-card counts).

## Main engine (single changes, by hand: MoMoE's generate.cpp differs by ~17K lines)

1. e08288313: a window dropped after STOP undoes its QSA tails and PLE history (drafting paths).
2. 5eedc4a7a (#10775, #10735): exit on a fatal GPU error after the sticky error was consumed; DFlash2 stream fallback.
3. 1080bd06f: copy-drafting lookup window retried after cold first rounds.
4. dd7d07b4a: cudaHostAllocPortable for mapped memory, strict-IOMMU P2P check (touches --helper-tier: firefly).
5. 99d1d05e3: --batch-mtp on a short card drops drafters, keeps slots (new code, header-only rule).
6. STRATA_REPEATABLE (ad91cabfe, 07796e887, e5e35d2d7, ea05812c1): opt-in repeatable runs for A/B checks.
7. e93a95ef5: wake the PCIe link before the bandwidth probe.
8. 74b5ae982 (guards only): prompt stager bounds, non-resident slot error.

## Server and setup (single changes)

Parallel path: 642d27b6a's give-way rule (#9741), first-admission order across retries, per-leg progress reset, a slot
ending at max_new reads its BDONE (#7491). API: Anthropic thinking signature (#8535), a template that already closed
thinking (a01307683), tool calls rendered back as written (#5979, conversation cache), parser fixes (6a134bcc2,
18c528b4f, 765a276b2, the closing-tag stub, the reasoning invoke dialect), SSE as chunked HTTP/1.1 (564d85431 +
96d5c5ee2), charset=utf-8 (8f301fa62), min_p 0 and seed -1 passed on (c65f7f2e4), Codex tools per conversation,
config max_tokens default (545456d15: check Studio's contract first), the tool-picture cache past 64 (60c6f27dc),
SIGABRT and unknown-argument start messages (bae172aab, 56bb97765), done: line diagnostics (dbab76d41), the
downloader's connection reuse (0cdac413d + 96d5c5ee2). Some parser ports need older upstream helpers MoMoE lacks.

## src/dsv41 from Project Maya (single changes, rewritten: Maya renamed strata to maya at v1.1.75)

Maya v1.2.44 still runs the original release (1017) beside 1214. Small and worth it: ad67d7b9 (requests wait for the
GEMM warm-up: two-GPU hang), e9553b05 (CPU pool run() one caller at a time), 79628d75 (bf16_rn by arithmetic on CUDA),
9659ae12 (--tp pairs cards a few MiB apart), 331e0795 (huge pages only when asked: start 296 -> 105 s), 77c50fcb
(Engram reader threads). Larger: the second-generation CPU rows for IQ2/IQ3/IQ4 (0e32d59b, 478518cc), Q6_K/Q8_0
multi-column GEMVs (89284b75), DSpark lazy rows (b1724708). Not now: Maya's --parallel (weeks; base 5da555f7, v1.1.34).

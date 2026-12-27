# Upstream Strata: how and where its code comes in

MoMoE started as a fork of [Strata](https://github.com/Niko1221/Strata) and still uses several of its engines. This page is the policy for taking upstream's changes, and the record of what was last reviewed. Each check of upstream starts here and ends by updating the table below.

## The policy (2026-12-08)

1. **Vendored copies are updated whole, never edited.** `engine-q4/` (Qwen4 on a PC) and `src/inkling2` (strata-inkling) are upstream's source copied as it is. An update replaces the copy with upstream's at a release tag (or a named commit), leaving out the same parts, then: build, convert, and measure speed and results against the copy before it on the machines we have. It happens when a release brings something we use, not on every release. A fix that only we need goes to upstream as a report, not into our copy.
2. **MoMoE's forks take single changes.** The main Strata engine (top-level `src/`, `include/`; Flash-Next, Swift, Coder, the Qwen3.6 family), the server (`serve/`) and setup (`setup.py`) are ours. From upstream they take one change at a time: correctness fixes for paths we run always, speed changes only when measured faster on our machines, each with a `Co-authored-by` line for its author. No wholesale syncs: the attempt (branch `strata-0.2.27-sync`, kept locally) measured little gain beyond noise and would have made every later sync a port of MoMoE's own changes.
3. **Where new code goes.** MoMoE's own work goes into its forks and its own engines (`momoe-cuda`, `momoe-metal`). Integration of a vendored engine (its install, config, drafting) lives in setup and the server, never inside the vendored copy.

## Last reviewed

| Ours | Upstream source | Last taken | Last reviewed |
| --- | --- | --- | --- |
| `engine-q4/` (Qwen4, NVIDIA PCs) | `engine/`, whole | v0.2.44 (2026-12-27) | v0.2.44 (design/upstream-2026-12.md) |
| `src/inkling2` (strata-inkling) | its engine, whole | 8db8753d5, engine 0.1.71 (2026-12-01) | 8db8753d5 (no changes to it up to v0.2.29) |
| Main Strata engine | single changes | d6712de45 (2026-12-08, below) | v0.2.33 (2026-12-16, below) |
| Server, setup | single changes | a16119dac, 0bf690c8b, the prepared-file stamps (2026-12-08); the dense arena for engine-q4 (2026-12-16, below) | v0.2.33 (2026-12-16, below) |
| `src/dsv41` (DeepSeek, from Project Maya) | single changes | Maya v1.1.17, fixes up to v1.1.36 (`third_party/project-maya/NOTICE.md`) | Maya v1.2.0 surveyed 2026-12-05 |

Not taken on purpose: upstream's engines for its own `.strata` files (`src/q4lite`, `src/ling32`), its desktop app and GUI, and its route preferring experts already on the card (measured to hurt tool use: [ROUTE_PRIOR.md](../docs/ROUTE_PRIOR.md)).

## Main engine: 0.2.25 to 0.2.29 (reviewed 2026-12-08)

219 upstream commits touched the shared engine code. Most were for hardware or models this engine does not run: Qwen4's own build, AMD (RDNA2/3, Strix Halo), RTX 50 (sm_120), Volta and Pascal, Ling-3.2's attention, Inkling, the looped core.

Taken:

- d6712de45: CUDA 12.9 and 13.0 compile "store an fp16 scale as two bytes" into a conversion of its value. On the RTX 4070 Ti with CUDA 13.0, our Q8_0 quantize kernel wrote 3,805 of 4,096 scales wrong. Both places that do it are opt-in here (`STRATA_HC_Q8` on NVIDIA, the experimental CPU-order expert arithmetic), so the default path is unchanged. Test: `q8_scale_bytes_test`.

Looked at and not taken:

- 5228e47c6 (prompt plans per card): matters only when an RTX 50 card (the only one with the fused prompt path on by default) shares a layer split with another card. We have no RTX 50 card to test it on.
- 44ec2414d (a hang on the RTX 3090 and 4060 Ti): in `dense_i8_tc.cu`, a kernel file added after our fork. The other two parts are opt-in switches we don't have.
- 3d1403a3e (P2P test race): our test copies with `cudaMemcpyPeer`, which waits for the memset; the race is not there.
- a43fe8c5a (a missing `__syncwarp`): in a top-k kernel we don't have.
- af34ea030 (a CPU expert pool stall): in upstream's prefetch, which our pool does not have.
- 4d8da87dc, f533df61e, 0854b4889, 9f7f0a994, 4f525ac3f, 7714422e2: RTX 50 MXFP8, test-only paths, AMD-only switches, Qwen4's file format, or Windows with 64-token windows.

## Server and setup: 0.2.24 to 0.2.29 (reviewed 2026-12-08)

About 200 commits, most for upstream's desktop app, Windows, Intel, AMD and Mac paths, Ling-3.2, Inkling, and its own Qwen4 `.strata` builds.

Taken:

- a16119dac: a code block closed together with `</think>` kept the answer inside the thinking, so the reply came back empty.
- 0bf690c8b: a shared-prefix request whose prefix the chat template refuses to render alone (Qwen's templates, a system message only) answered 400. It now goes on without the prefix.
- 909e30c3f, 8a25bfefd (the idea, written for our setup): Qwen4's trunk view, pack and draft layer are made again when the model file or the tool's output changes.

Not taken yet:

- Qwen's new draft layer for Qwen4 (2026-12-07, 0645bcfe1). Upstream builds the drafter from Qwen's own files; we use the one inside Unsloth's file, which is older. Worth measuring.
- More Qwen4 files: Unsloth's UD-Q5_K_XL, UD-Q6_K_XL and UD-Q8_K_XL (0bc0dab2a), and ISTA-DASLab's three GSQ-RCO files (22e14549a, 1344cae5e), which engine-q4 0.2.29 can now run.
- Opt-in extras without numbers on our cards: the DFlash2 drafter for Qwen4, Loop, 1M context.

## 0.2.30 to 0.2.33 (reviewed 2026-12-13 and 2026-12-16)

`engine-q4` took 0.2.33 whole. `src/q4lite` is now part of the copy: upstream's shared CPU code compiles three of its files. Without drafting the results are the same as 0.2.29's (the same top token at all 4,995 positions), and with drafting the speed is level (RTX 4070 Ti, the same day).

Main engine: nothing taken. The fixes are for RTX 30, AMD (R9700, Strix Halo), Qwen4's own build, or a shared K/V pool this engine does not have; one corrects opt-in debug switches set to 0.

Server and setup: of upstream's three new start options for Qwen4 on NVIDIA, measured on the RTX 4070 Ti with drafting:

- taken: `STRATA_NATIVE_DENSE_ARENA=1` (c3ae105ee), the dense projections in one VRAM slab: 9% more cached experts, chat 3-5% and the 16K prompt 2% faster, the same results;
- not taken: the calibrated expert profile (eb09281d3) and drafting less past a 3K prompt (b90337aab), no gain beyond the noise on this card.

The rest is upstream's app, Intel Arc, AMD and its own `.strata` builds.

# Qwen4-35B-A3B on 2× Arc Pro B70 — maximising decode tok/s (llama.cpp SYCL)

Date: 2026-12-06/07. Build: llama.cpp b13001 (`/opt/llama-b13001`), SYCL backend.
Model: `Qwen4-35B-A3B-UD-Q6_K_XL` (Unsloth), engram table kept out of VRAM.
Hardware: Ryzen 9, 121 GB usable RAM, 2× Intel Arc Pro B70 32 GB (32656 MiB per device).

**Result: 33.3 → 69.3 tok/s (2.08×) from two flag changes.** Both are MoE-specific and
one of them inverts the conclusion of `b70-llamacpp-modello-prestazioni-tensor-vs-layer.md`.

## Measurement log

All runs: same prompt, `--temp 0`, `-np 1`, `-fa 1`, KV f16, ~1K context depth,
`predicted_n` ≈ 1000. MTP off unless stated.

| # | configuration | ms/token | tok/s |
|---|---|---:|---:|
| 1 | `-sm tensor` | 30.056 | 33.27 |
| 2 | `-sm layer` | 14.867 | 67.26 |
| 3 | `-sm layer` + `GGML_SYCL_XMX_GATHER_TYPES=0` | **14.423** | **69.33** |
| 4 | #3 + `--spec-type draft-mtp --spec-draft-n-max 2` | 20.858 | 47.94 |
| 5 | 1 GPU + `GGML_SYCL_ENABLE_GRAPH=1` + GATHER=0 + MTP n=2 | 18.276 | 54.72 |

## Finding 1 — the regime is dispatch-bound, not bandwidth-bound

Active bytes per decoded token (estimate): backbone 30.5 GB for ~35B params ⇒ ~6.97
bit/param; the ~3B active params of "A3B" ⇒ **~2.6 GB/token**.

| configuration | effective GB/s | % of 526 GB/s per card |
|---|---:|---:|
| `-sm tensor` | 87 | 16% |
| `-sm layer` + GATHER=0 | 180 | 34% |

526 GB/s per card is the figure measured on the dense Qwen3.8-27B (see the tensor-vs-layer
doc). At best, one third of it is reached here. The GPUs sit at ~100% utilisation while
moving a third of the data they can move: they are busy dispatching, not reading.

Root cause, documented upstream: on SYCL/Intel Arc the per-kernel dispatch cost is
100–500 µs against ~5 µs on CUDA, and MoE trails because of `MUL_MAT_ID` expert dispatch
overhead (llama.cpp issue #23533). Same signature elsewhere: a Gemma 26B-A4B does 134 t/s
on a 3090 and ~30 t/s on a B70 — slower than the 9B *dense* model at ~54 t/s.

**Everything below follows from this one fact.**

## Finding 2 — layer split beats tensor split by 2.02× on MoE

This is the opposite of the dense result (+16% for tensor) and the two are consistent, not
contradictory:

- Bandwidth-bound (dense): tensor split halves each GEMV's width, costing 1.72× in per-card
  efficiency, but doubles parallelism ⇒ net 2/1.72 = 1.16×.
- Dispatch-bound (MoE): parallelism is not the scarce resource. The extra kernels are paid
  for and return nothing.

Corollary, confirmed externally: on 3090s llama.cpp does 115 tok/s on one card against 111
on two — the second card buys context, not speed. Measured here too: single card and dual
card in layer split differ by ~1% in cycle time (42.96 vs 43.54 ms at n=2).

→ **Keep both cards for the context headroom, use `-sm layer`.** At short context one card
is equivalent and frees the other.

## Finding 3 — MTP is structurally a loss here (not a tuning problem)

Run #4, worked through with the model `ms/cycle = V + n·d`:

```
cycles           = predicted_n − draft_n_accepted = 957 − 499 = 458
ms/cycle         = 19940.157 / 458 = 43.54 ms
effective depth  = draft_n / cycles = 916 / 458 = 2.00   (no hidden p-min)
acceptance (a)   = 499 / 916 = 0.545
d                = (43.54 − 14.423) / 2 = 14.56 ms
```

Speculation pays iff `(1 + a·n)/(V + n·d) > 1/V`, which reduces to **`a > d/V`**.
Here d/V = 1.01, and acceptance is ≤ 1 by definition ⇒ **no depth can win**. The
per-position acceptance counters are not needed; the conclusion does not depend on them.

Why it works on the dense 27B and not here — both terms move the wrong way:

| model | V | d | d/V | MTP |
|---|---:|---:|---:|---|
| Qwen3.8-27B dense Q8, layer | 59.8 ms | 7.17 ms | 0.12 | +2.2× |
| Qwen4-35B-A3B Q6, layer | 14.42 ms | ~14.56 ms | ~1.0 | −31% |

V collapses 4× because the MoE reads 2.6 GB instead of 31.5 GB. d *grows* 2× because
Qwen4's drafter pipeline is heavier (nextn head with its own attention, QSA indexer, engram
lookups) and is not fused on SYCL. Dispatch is a fixed cost: harmless when V is large,
fatal when V is small.

Caveat worth re-testing: a dual-B70 report in issue #23533 gives MoE MTP as +19% at 4k,
+78% at 32k and +143% at 61k. V grows with context depth while d grows less, so the sign
of this finding may flip at the context depths of real agentic work. **Untested here.**

## Finding 4 — SYCL Graph is a dead end on MoE

Run #5 moved the cycle time by 1.3% (noise floor 0.3%). Expected:

- Graphs are switched off automatically for models with CONCAT or MoE nodes (llama.cpp
  PR #30916).
- The PR that would allow graph capture for MoE decode (#25089) was **not merged**; a
  maintainer stated the SYCL graph "is not ready now".
- The SYCL docs say `GGML_SYCL_ENABLE_GRAPH` is off by default because the graph is still
  in development with no performance benefit.
- Independent sweep on the same card: `GGML_SYCL_ENABLE_GRAPH=1` → pp 1450.0 / tg 15.79,
  i.e. no effect (discussion #27593).

The same sweep reports `GGML_SYCL_USE_ASYNC_MEM_OP=0`, `ENABLE_MKL_FA=0`, `ENABLE_DNN=0`,
`ENABLE_VMM=0`, `ENABLE_ESIMD=0`, `NO_PINNED=1` as having no effect either. No environment
variable fixes the MTP dispatch overhead.

## Working command

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:* \
GGML_SYCL_DEV2DEV_MEMCPY=2 \
GGML_SYCL_XMX_GATHER_TYPES=0 \
/opt/llama.cpp/llama-server \
  -dev SYCL0,SYCL1 -sm layer \
  -m /nvme/gguf/qwen4/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  -c 131072 -ngl 999 --fit off \
  --load-mode mmap --lazy-mode auto -ot per_layer_token_embd=CPU \
  -fa 1 -ctk f16 -ctv f16 \
  -np 1 -b 4096 -ub 1024 \
  --jinja --reasoning on \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 192.168.1.200 --port 8000 --metrics
```

Notes on individual flags:

| flag | why |
|---|---|
| `-sm layer` | Finding 2. Worth 2.02×. |
| `GGML_SYCL_XMX_GATHER_TYPES=0` | +3.1% measured. Controls the weight formats allowed in XMX dequant-GEMM and applies to **MoE `MUL_MAT_ID` only** — exactly the bottleneck kernel. Costs ~4.5% prefill (reported), so the trade reverses on long prompts. |
| no MTP flags | Finding 3. |
| `-ctk f16 -ctv f16` | Only 10 of 40 layers hold a KV cache (~20 KiB/token), so f16 is cheap below ~128K and avoids dequantisation. Independent sweep: 15.79 (f16) / 15.72 (q8_0) / 15.69 (q4_0) at short context. |
| `--fit off` | `--fit` does not work with tensor split and the context ceiling has to be found by hand anyway. |
| `--lazy-mode auto` | Default; llama.cpp decides whether the engram goes to RAM or stays on SSD. `on` forces SSD, `off` pre-loads ~22 GB into RAM. The exact criterion `auto` applies is **not verified** — check `--help`. |
| `-ot per_layer_token_embd=CPU` | Without it, llama.cpp tries to put the 21.8 GB engram table in VRAM. |
| no `--cache-ram 0` | It does not touch decode but forces a full prefill on every turn of a multi-turn session. |

## Do not touch (measured, same card)

| setting | effect |
|---|---|
| `GGML_SYCL_ENABLE_OPT=0` | **−68% generation.** It is the documented workaround for the reorder-corruption issue #21893; the price is the whole reorder optimisation. |
| `GGML_SYCL_PRIORITIZE_DMMV=1` | −12% generation. |
| `GGML_SYCL_ENABLE_FUSION=0` | −2% generation, −2.6% prefill. |
| `ZES_ENABLE_SYSMAN=1` | The SYCL docs recommend it with `--split-mode layer` (free-memory query only). **Leave it off**: it enables exactly the sysman queries that `b70-engine-reset-sintesi.md` identifies as the trigger for `ccs` resets. |

## Not measured — open leads

1. `GGML_SYCL_FA_ONEDNN=0` + `SYCL_UR_USE_LEVEL_ZERO_V2=0`. Measured in pair on the same
   card: tg 16.59 vs 15.79, **+5% generation**. Caveat from the same thread: with oneDNN
   *on*, prefill is 13–49% faster between 10K and 65K context, so this is a decode-for-
   prefill trade that the short-context sweep cannot see.
2. **Context depth.** Everything above is at ~1K. Decode on SYCL degrades ~2.4× from 1k to
   64k on this card (Vulkan degrades ~8×, issue #28721), and the MTP verdict may flip
   (Finding 3). The depth scan is the single most relevant missing measurement for agentic
   use.
3. **Prefill.** Never compared cleanly here (4 cached tokens vs 38 uncached). Split mode and
   `GATHER_TYPES` may well have the opposite sign on prefill; a dual-B70 report gives
   tensor split at ~855 t/s against ~1150 on one card at a 4K prompt.
4. **Lighter quant.** Being dispatch-bound, the byte count matters sub-linearly, so the
   1.33× that Q6→Q4 would give under a bandwidth model will not fully materialise. External
   reference on this card: a 35B-A3B-class MoE at Q4_K_M, single card, 54.7 tok/s on an
   April 2026 build — already below the 69.3 reached here at Q6.
5. **Engram on SSD.** `--lazy-mode on` with the page cache dropped first
   (`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`), otherwise 121 GB of RAM serves the
   table and the measurement is void. Verify with `VmRSS` (~1–2 GB vs ~22 GB) and
   `iostat -x 1`. Estimated cost: 16 row lookups/token × ~156 KB ≈ 2.5 MB/token, ~170 MB/s
   at 69 tok/s — negligible bandwidth, but 16 synchronous page faults at 100–200 µs each
   could add 1.5–3 ms to a 14.4 ms V.

## Methodology notes

Confirms the rules in `b70-llamacpp-modello-prestazioni-tensor-vs-layer.md`, with one
addition that mattered here.

- **Read cycle times, not tok/s.** Run #5 looked like a 14% win over #4; the cycle time was
  flat and the whole difference came from acceptance (0.545 → 0.678), which is text
  variance at fixed configuration.
- **Check the effective depth** (`draft_n / cycles`) before trusting a speculation run: it
  reveals a non-zero default `p-min` truncating the draft.
- **Sanity-check V against a byte budget.** Dividing the estimated active bytes by the
  measured ms/token gives an effective bandwidth; comparing it to the card's known figure
  says immediately whether the run is bandwidth-bound or dispatch-bound, and that
  classification decided every parameter below it.
- **Conclusions from llama.cpp parameter docs do not transfer across regimes.** The dense
  tensor-split result stood for eight months and was wrong by a factor of 2 for this model.

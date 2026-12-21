# Exact long-prompt QSA scorer on RX 7800 XT (gfx1101)

Measured locally on 28 October 2026: Linux 7.0.0-38-generic, RX 7800 XT 16 GB, Ryzen 5800X3D, 64 GB DDR4. HIP engine 0.1.53, base commit `46c152a1310f77cd2f0ce2c7cd213962df14fe83`, local source change admitting gfx1101 to the opt-in scorer. The default remains unchanged. CUDA, SYCL and other cards were not built or tested here.

IQ3_XXS Qwen3.8-Flash-Next; context 262000; K8/V8; KV resident 32768; prefill chunk 16384; existing tuned profile and route tail 7 in both arms. Same executable SHA-256 `4c3d749511925bc3c21cc620204ae9f32ab900cfce385a33b8d298503cb2c2f7`. Four fresh starts in A/B/B/A order, zero prefix reuse, 250606 prompt tokens, thinking none, temperature 0, seed 42, max_tokens 256. The answer contains the same three correct retrieval codes in all four runs (39 output tokens). Loading time excluded.

| Run | Prompt seconds | Prompt tok/s | Retrieval |
|---|---:|---:|---|
| scores_long_off_a | 182.069 | 1376.4 | 3/3 |
| scores_long_on_a | 144.104 | 1739.1 | 3/3 |
| scores_long_on_b | 143.354 | 1748.2 | 3/3 |
| scores_long_off_b | 182.514 | 1373.1 | 3/3 |
| Off mean, N=2 | 182.291 | 1374.8 | 3/3 |
| On mean, N=2 | 143.729 | 1743.7 | 3/3 |

The ratio of mean prompt times gives **+26.83% throughput / -21.15% time**, saving 38.56 s on this prompt. [Raw timing summary](summary.json). Fixture SHA-256: `83c335aa59253db94f2fd7aaaf331cb987789729446b273e373e3930b67cd1d6`; the fixture and full local harness/configs are retained in the user's session archive, not bundled here.

The new dispatch requires `STRATA_SCORES_THREAD=1`, at least 64 queries and 16385 live index blocks. The trace confirms engagement on gfx1101. Short prompts and decode keep the old path. A complete production README request (12589 prompt tokens) returned 1647.6 prefill and 57.3 decode tok/s, 2136 output tokens, stop. No general decode gain is claimed.

## Correctness

The existing `qsa_scores_gfx1100_parity --full` test was extended to admit gfx1101. All 35 cases passed: 26 expected candidate cases, 223664777 scores and 11895800 selected IDs equal bit for bit; padding and allocation guards intact. Includes dispatch limits, tails, NaN/Inf and ties. [Full parity and GPU event timing log](qsa-parity.log). Scorer-only speedups were 4.15–5.01×; those are distinct from whole-prompt throughput.

Using an existing configured HIP gfx1101 build:

```sh
.venv/bin/cmake -S . -B build-hip -DSTRATA_PARITY_GFX1100_QSA_SCORES=ON
.venv/bin/cmake --build build-hip --target strata qsa_scores_gfx1100_parity -j2
STRATA_SCORES_THREAD=1 STRATA_SCORES_THREAD_TRACE=1 LD_LIBRARY_PATH=/opt/rocm/lib build-hip/qsa_scores_gfx1100_parity --full
```

Exactness is established for the tested score/selection cases. This is not a model quality, coding, perplexity or long-duration stability evaluation. Other approximate kernels already enabled in the user's profile are unchanged. New end-to-end measurements cover IQ3 only; IQ2/Q2 were not benchmarked again.

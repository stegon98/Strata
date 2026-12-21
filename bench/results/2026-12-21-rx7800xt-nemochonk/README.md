# NemoChonk UD-Q4_K_XL on RX 7800 XT (gfx1101)

Measured on 21 December 2026: Linux 7.0.0-48-generic, RX 7800 XT 16 GB on PCIe 4.0 x16, Ryzen 7 5800X3D, 64 GB DDR4. Base commit
`7c98495a3`. Model: NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL GGUF with a rank-2 LoRA (Hierophant). Context 8192, KV BF16, VRAM reserve
2.8 GiB, 8 CPU threads, MTP off, `--promote 0`. Only this card and Linux were run.

Four fresh starts in A/B/B/A order. Each run has six requests: four short ones (30-43 prompt tokens) and two documents (2140 and 2573
tokens). 160 tokens generated per request, greedy, same expert profile (`orig/cal.eprof`) at every start. The longest prompt read in any
test was 4722 tokens, so a full context was not tested.

| tok/s, mean of two runs | Before | After | Ratio |
|---|---:|---:|---:|
| Prefill, documents | 182.4 | 757.8 | 4.16 |
| Prefill, short prompts | 136.1 | 163.6 | 1.20 |
| Decode after a document | 40.0 | 57.0 | 1.43 |
| Decode, short prompts | 47.5 | 58.0 | 1.22 |
| Decode, all | 44.7 | 57.7 | 1.29 |

Decode of the single runs: 45.2 and 44.1 before, 56.3 and 59.1 after. Every request is in [abba.csv](abba.csv). "Before" is the
previous commit of this branch (chunk 256, PCIe 5%, reuse 6). "After" uses the settings below.

## Build and settings

```sh
cmake -S engine/src/nemochonk/hip -B build-nemo-rx -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DNC_HIP_ARCH=gfx1101 -DNC_GFX1101=ON
cmake --build build-nemo-rx --target strata-nemochonk-pr nc_unit_test nc_lora_test
```

Run with `--chunk 2048` (1024 with MTP) and `--promote 0`:

| Variable | Value | Meaning |
|---|---:|---|
| `STRATA_NC_PCIE_PERCENT` | 100 | Share of a layer's missing experts that a prefill chunk may send over PCIe |
| `STRATA_NC_PCIE_MIN_REUSE` | 14 | Tokens of the chunk that must use an expert before it is sent |
| `STRATA_NC_SWAPS` | 4 | Experts moved into VRAM per generated token. 0 or unset is off |
| `STRATA_NC_SWAP_RAM_MIB` | 2048 | RAM for the copies that make those moves possible |

## What changed

- Prefill sends reused experts to the GPU through four small staging buffers.
- In RAM, `w2` is stored by column. On average 14% of an expert's hidden values are not zero, and the CPU reads only those columns.
- VRAM follows the conversation: the experts used most recently replace the least used ones.
- In decode, kernels read and write pinned RAM directly instead of using separate copies.
- Smaller scratch buffers, and router gates in BF16 when that is exact, leave room for more experts in VRAM.

All of it is behind `NC_GFX1101`, which is off by default. A gfx1100 build without it compiles but was not run. CUDA and SYCL were not
built.

## Correctness

Both engines read the same forced text, one token at a time after the prefill, and the full logits were compared.

| Against "before", run 1 | Positions | Same top-1 | Mean KL |
|---|---:|---:|---:|
| Text 1, "before" run 2 | 161 | 154 | 0.0030 |
| Text 1, "after" | 161 | 157 | 0.0030 |
| Text 2, "before" run 2 | 301 | 293 | 0.0018 |
| Text 2, "after" | 301 | 291 | 0.0018 |

The difference is the same size as the run-to-run noise. `nc_unit_test --rx-check` and `nc_lora_test` (288 cases) pass. The full
`nc_unit_test` passes without `test_peer_direct_signal_mxfp4`. That two-GPU test hangs on this card with the "before" sources too.

Not tested: runs of several hours, a full context, MTP depth 2 and 3, and perplexity on a corpus.

## Tools

`bench.py NAME --exe ENGINE --prompts all --gen 160 --set chunk=2048 --set cpu-threads=8` runs one arm. It needs a local
`strata-nemochonk-q4.json` in the repository root. `forced_logits_patch.py` adds the forced-text mode to a copy of `nc_main.cpp`,
`forced_logits_run.sh` runs it and `forced_logits_compare.py` compares the results.

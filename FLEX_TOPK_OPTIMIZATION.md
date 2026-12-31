# Flex Top-K specialization

Flex selects small `k` directly for floating-point and integer tensors. At the baseline
`76544f561e1023634bace59d631a22e597124c97`, all three operations sorted the full axis, even
for `k = 1`. The float and integer bridges forward the public calls through `burn-dispatch` to
the six Flex overrides in `ops/float.rs` and `ops/int.rs`.
[Shared selection kernel](crates/burn-flex/src/ops/topk.rs)

## Public behavior and reference results

Each call resolves negative dimensions and replaces the length `n` of `dim` with `k`.
Values keep the input dtype. Indices are coordinates along that axis in the logical view.
[Tensor API](crates/burn-tensor/src/tensor/api/orderable.rs)

| Public call | Valid `k` | Descending Flex reference, taking the first `k` positions |
| --- | --- | --- |
| `topk(k, dim)` | `0 <= k <= n` | `sort` for values |
| `topk_with_indices(k, dim)` | `0 <= k <= n` | One `sort_with_indices` for both outputs |
| `argtopk(k, dim)` | `0 <= k < n` | `argsort` for indices |

The baseline selects these prefixes using `int_arange(0..k)` and one `select` per output.
Only the indexed sorts build full-size index buffers. The values-only default chooses the range
dtype with `internal_index_dtype(device, k)`.
[Float defaults](crates/burn-backend/src/backend/ops/tensor.rs) ·
[Integer defaults](crates/burn-backend/src/backend/ops/int_tensor.rs)

## LLM benchmark configurations

`crates/burn-backend-tests/benches/llm_topk.rs` uses published model configuration fields.
Dense decode rows use `vocab_size`. MoE routing rows use the number of routed experts and the
model's configured experts-per-token value. The benchmark's `k = 20` is a workload parameter,
since decoding `top_k` is not a model architecture field. The model sizes in a row name are the
published model identifiers, not estimates derived from the benchmark.

| Model family | Published sizes included | `vocab_size` | Routed experts | Experts per token |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5 | 0.8B, 2B, 4B, 9B, 27B | 248,320 | dense | — |
| Qwen3.5 MoE | 35B-A3B, 122B-A10B, 397B-A17B | 248,320 | 256 / 512 | 8 / 10 |
| Qwen3.8 | 27B, Flash-Next (125B total, 6B active) | 248,320 | 512 for Flash-Next | 10 for Flash-Next |
| Gemma 4 | E2B, E4B, 12B, 31B | 262,144 | dense | — |
| Gemma 4 MoE | 26B-A4B | 262,144 | 128 | 8 |
| GPT-OSS | 20B, 120B | 201,088 | 32 / 128 | 4 |
| DeepSeek-V3.2 | official release | 129,280 | 256 | 8 |
| GLM-4.7 | GLM-4.7, GLM-4.7-Flash | 151,552 / 154,880 | 160 / 64 | 8 / 4 |
| Kimi K2.5 | 1T | 163,840 | 384 | 8 |

The values come from the corresponding published `config.json` files checked on 2026-12-31.
Qwen3.5, Gemma 4 and Kimi K2.5 keep the text model fields under `text_config`, which is the
nested object used for these rows.

- [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json), [Qwen3.5-35B-A3B config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json), and [Qwen3.5-397B-A17B config](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)
- [Qwen3.8-27B config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) and [Qwen3.8-Flash-Next config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)
- [Gemma 4 E2B config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json) and [Gemma 4 26B-A4B config](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json)
- [GPT-OSS-20B config](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) and [GPT-OSS-120B config](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
- [DeepSeek-V3.2 config](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json)
- [GLM-4.7 config](https://huggingface.co/zai-org/GLM-4.7/blob/main/config.json) and [GLM-4.7-Flash config](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/config.json)
- [Kimi K2.5 config](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/config.json)

For either public index output, `checked_index_dim` requires the configured integer dtype to
represent `n.saturating_sub(1)`, even for `k = 0`. With I8 indices, length 128 fits and length
129 fails. Values-only `topk` can still select coordinate 128. On an empty axis only `topk` and
`topk_with_indices` accept a call, with `k = 0`.

Flex uses native order for signed and unsigned 8-, 16-, 32- and 64-bit integers. F32 and F64
use integer keys equivalent to `total_cmp`. Descending order puts positive NaNs above positive
infinity, `+0.0` before `-0.0` and negative NaNs below negative infinity. F16 and BF16 widen
to F32 for comparison and narrow selected values as in Flex sort. This round trip can quiet
signaling NaNs. With one finite value and one negative NaN, Top-1 returns the finite value
and `max_dim` propagates the NaN.

The backend `argtopk` documentation calls for lower coordinates first on ties. Flex's two
indexed sorts use `sort_unstable_by` with value-only comparisons and can permute ties
differently. Each operation preserves its own sort's result on the same toolchain.
[Flex sort kernels](crates/burn-flex/src/ops/sort.rs)

### Autodiff and quantization

Tracked float `topk` calls `B::float_topk_with_indices` with a saved-index dtype wide enough
for the full input axis. `SortDim` scatter-adds the gradients at those coordinates into a zero
tensor of the input shape. Untracked `topk` calls `B::float_topk`. Explicit float
`topk_with_indices` also calls the backend's paired Top-K directly. Its tracked path shares
the returned indices with `SortDim`, retaining only `k` coordinates per row for backward.
Only the values carry gradients. [Autodiff operations](crates/burn-autodiff/src/ops/tensor.rs) ·
[Backward pass](crates/burn-autodiff/src/ops/sort.rs)

Quantized `topk` and `argtopk` dequantize before calling the float operations. `q_topk`
dynamically quantizes the selected values. `q_topk_with_indices` quantizes the full result of
its paired sort before `q_select` and `int_select`, so each operation needs its own reference.
[Quantized defaults](crates/burn-backend/src/backend/ops/qtensor.rs)

## Selection and fallback

Flex checks the dimension, `n <= isize::MAX` and `k <= n` before accessing data. A zero in the
input shape or `k = 0` takes the empty path. It checks the output dimension product from left
to right, matching `TensorData`. For `r = usize::MAX / 4 + 2`, `[r, 1, 0]` is readable and
`[r, 4, 0]` overflows before the zero. For `[0, r, 4]`, the count fits and Flex uses zero
strides to avoid overflow when building the empty layout. For nonempty results, Flex checks
the logical input element count for `usize` overflow before either selection or full sorting.

- Values-only selection on a broadcast axis reads the repeated value once per row and writes
  the `k` outputs directly, preserving the half-precision conversion used by sort.
- **Top-1** reduces the row to its maximum in `O(n)` time with constant per-row scratch.
  Indexed outputs then locate that value and check whether another maximum requires full sorting.
- For `k > 1`, unit-stride rows are checked for strict ascending or descending order and the
  winners are read directly from the corresponding end.
- Otherwise, let `keep` be `k` for values only and `k + 1` for indexed outputs. For
  `k > 1` and `n >= keep + ceil(keep / 2)`, selection partitions candidates and retains the
  best `keep`. If `keep < ceil(n / 8)`, it uses batches of at most `2 * keep` candidates and
  filters subsequent values against the cutoff. Otherwise it partitions the full row once.
  The final candidates are sorted before writing the first `k` entries.
- Larger selections sort the full row and write its first `k` entries. Scratch is reused
  across rows or per Rayon job. A full-row partition or sort can use `O(n)` scratch.

For indexed selection, a tied maximum at `k = 1` or adjacent equal keys among the best `k + 1`
for larger `k` trigger a full sort of that row from its original logical order. The extra key
detects a tie across the cutoff. Scratch holds coordinates for index-only outputs and rank-one
paired outputs, or coordinate/value pairs for other paired outputs, matching the corresponding
unstable sort's permutation. Other rows keep their selection results.

### Views, output storage and parallelism

Selection reads views directly, including transposes, offsets, negative strides and broadcasts.

For `[B, C, N]` along `C`, rank `r` goes to `(b * k + r) * N + j` and its index is the source
coordinate `c`. Selection allocates contiguous buffers for the requested outputs and writes
coordinates directly at the requested integer width, avoiding an intermediate cast buffer.

With `rayon`, selection parallelizes blocks over the dimensions before `dim` when the pool has
more than one thread, there are multiple blocks and the input has at least `256 * 1024` logical
elements. Each block includes all columns after `dim`, so non-final axes are supported too.
The kernel uses `core` and `alloc` and supports Flex's `no_std` configuration.

## Run the current Divan benchmarks

Run from the repository root. Each operation has a full-sort reference in the same executable:

| Operation | Selection benchmark | Full-sort reference |
| --- | --- | --- |
| Values | `values` | `values_full_sort` |
| Values and indices | `with_indices` | `with_indices_full_sort` |
| Indices | `indices` | `indices_full_sort` |
| Paired forward and backward | `with_indices_backward` | `with_indices_backward_full_sort` |

The references construct the range, sort the entire axis and select the first `k` positions
inside the timed closure. They measure the original decomposition through the public Tensor API;
use two revision-specific executables when measuring an exact before/after code change.
All inputs use the same seed and are created outside timing. The shared harness synchronizes
the device inside timing and reports any skipped cases after the benchmark table.

```sh
for round in 1 2 3; do
  for threads in 1 4; do
    BURN_DEVICE=flex RAYON_NUM_THREADS="$threads" cargo bench --locked -p burn-backend-tests \
      --no-default-features --features std,flex,flex-simd,flex-rayon,bench-disable-alloc \
      --bench reduce_ops -- topk --threads 1 --sample-count 51 --sample-size 1 --timer os --color never
  done
done
```

There are 82 operation cases and 68 full-sort references. Cases 681–683 at axis length 1024
straddle the full-sort boundaries: values-only partitioning ends at 682, and indexed
partitioning ends at 681 because it retains one extra candidate for tie detection.
Cases 767–769 and 1023 cover larger prefixes. The backward benchmarks enable gradient
tracking before timing, then run both forward and backward inside each timed call.

Compare the median of the three run medians for the same operation, input and Rayon thread
count. Speedup is reference latency divided by selection latency. Divan's `--threads 1` sets
one benchmark caller; `RAYON_NUM_THREADS` independently sets the kernel's worker count.
Treat small differences within the run-to-run spread as inconclusive. Use `--skip full_sort`
to run only the selection cases when comparing saved binaries.

Measure allocations separately with `RAYON_NUM_THREADS=1` and remove `bench-disable-alloc`
from the features. Divan reports allocation counts and requested bytes on the calling thread,
so the single-thread configuration also captures kernel allocations. Keep the profiler disabled
for the latency comparison.

## Measurements from 2026-12-30

Apple M4, Rust 1.100.0, the locked dependencies, SIMD and Rayon enabled. Three fresh-process
rounds ran with one Rayon worker and three with four workers. All six runs completed all 150
cases without skips. Each case measured 51 single-call samples with one Divan caller and the
OS timer; allocation profiling was disabled. Values below are microseconds per call, taking
the median of the three reported medians. The reference is the explicit full-sort decomposition
in the current executable, separate from the frozen revision baseline below.

| Input | `k` | Operation | 1 worker: reference → optimized | 4 workers: reference → optimized |
| --- | ---: | --- | ---: | ---: |
| 8×128000 | 5 | `topk` | 16990 → 75.49 (225.06×) | 4619 → 42.04 (109.87×) |
| 8×128000 | 5 | `topk_with_indices` | 19910 → 77.24 (257.77×) | 5823 → 41.33 (140.89×) |
| 8×128000 | 5 | `argtopk` | 22820 → 78.83 (289.48×) | 6250 → 43.08 (145.08×) |
| 8×128000 | 5 | Paired forward + backward | 21310 → 110.6 (192.68×) | 7035 → 90.08 (78.10×) |
| 256×1024 | 8 | Paired forward + backward | 3856 → 192.4 (20.04×) | 1256 → 102.4 (12.27×) |
| 256×1024 | 1023 | Paired forward + backward | 4356 → 2639 (1.65×) | 1751 → 880.6 (1.99×) |

For the large-row paired forward/backward case, the three one-worker medians were 109–113 µs
for selection and 21160–21770 µs for the reference. The corresponding four-worker ranges
were 81.41–90.91 µs and 7025–7131 µs. These measurements apply to this CPU and input distribution.

Two simpler Flex selection variants were also measured and discarded. Replacing batching with
one full-row partition made the small-`k` large-row cases about 16–20× slower with one worker
and increased scratch from `O(k)` to `O(n)`. Moving the full-sort cutoff to three quarters
improved medium-sized prefixes but repeatedly increased some `k = 8` latencies by about
26–33%. The final Flex selection algorithm keeps its existing cutoff and batching. The retained
optimization removes the full-sort decomposition from Autodiff's paired Top-K and reuses
`SortDim` for backward.

The separate allocation run used one Rayon worker and 51 samples with Divan's profiler enabled.
Only its allocation statistics are used here. These are median total requests per call,
including output buffers and, for backward, the full input gradient.

| 8×128000, `k = 5` | Allocations: reference → optimized | Bytes: reference → optimized |
| --- | ---: | ---: |
| `topk` | 24 → 8 | 4.096 MB → 304 B |
| `topk_with_indices` | 42 → 12 | 16.38 MB → 696 B |
| `argtopk` | 29 → 8 | 12.28 MB → 360 B |
| Paired forward + backward | 113 → 62 | 32.77 MB → 4.1 MB |

Validation on the final implementation:

- All 43 shared Top-K tests passed in release mode with Flex, SIMD and Rayon, including
  checkpointing, empty-result gradients, quantized inputs, F16, index dtypes and IR capture.
- All 498 Flex library tests passed. Clippy with `-D warnings` passed for all targets of
  `burn-autodiff` and `burn-flex`.
- Both crates passed host `no_std` checks and `wasm32-unknown-unknown` checks using
  `cargo +1.100.0` for the matching Wasm sysroot.
- `cargo run-checks` passed formatting, typos, dependency audit, lint and feature/no-std checks,
  then failed `f16::forward::test_attention_prompt_transformer_heads` on a random F16
  attention comparison just beyond its tolerance. The same failure reproduced on unchanged
  baseline `76544f5`, and the attention kernel and test source are identical in both trees.
  Re-running the backend suite with that one case excluded passed 4733 tests; 39 remained
  ignored by the repository defaults and one was filtered out. The full validation command
  therefore remains unsuccessful because of that existing intermittent failure.

These runs cover Flex on the local Apple M4. GPU backend tests were not run.

## Divan measurements from 2026-12-29

On 2026-12-29, the current Flex kernel and the full-sort baseline ran on the same Apple M4
with Rust 1.100.0. Both used the locked dependencies and the same 44 cases from
[reduce_ops.rs](crates/burn-backend-tests/benches/reduce_ops.rs). Each version ran three rounds
with one Rayon thread and three with four. Each process used one Divan caller and measured 51
single-call samples per case. Baseline and candidate alternated execution order. All cases
completed without skips. The timed operation includes cloning the input handle, executing the
public Tensor API and synchronizing the device. Input setup occurs before timing, and allocation
profiling was disabled.

Latency is in µs per call. Each value is the median of the three run medians. The table uses the
[frozen baseline](FLEX_TOPK_BASELINE.md), and a fresh baseline run was used to check the comparison.
Speedup is baseline latency divided by candidate latency.

| Input | `k` | Operation | 1 Rayon thread | 4 Rayon threads |
| --- | ---: | --- | ---: | ---: |
| 8×8192 shuffled | 1 | `topk` | 871.7 → 4.124 (211.37×) | 879.7 → 4.458 (197.33×) |
| 256×1024 shuffled | 1 | `topk_with_indices` | 3578 → 127.5 (28.06×) | 1001 → 51.33 (19.50×) |
| 8×128000 shuffled | 5 | `topk` | 16770 → 465.7 (36.01×) | 4506 → 219.9 (20.49×) |
| 8×128000 shuffled | 5 | `topk_with_indices` | 19670 → 491.3 (40.04×) | 5640 → 216.4 (26.06×) |
| 8×128000 shuffled | 5 | `argtopk` | 22530 → 480.5 (46.89×) | 6160 → 214.2 (28.76×) |
| 256×1024 shuffled | 1023 | `argtopk` | 4001 → 2928 (1.37×) | 1234 → 830.2 (1.49×) |
| 8×8192, eight distinct values | 1024 | `topk` | 199.7 → 81.12 (2.46×) | 199.9 → 81.74 (2.45×) |
| 8×8192, eight distinct values | 1024 | `topk_with_indices` | 264 → 260.5 (1.01×) | 266.4 → 262.2 (1.02×) |
| 8×8192, eight distinct values | 1024 | `argtopk` | 260 → 219.6 (1.18×) | 260 → 220.7 (1.18×) |
| 8×8192 ascending | 64 | `topk_with_indices` | 119.1 → 18.74 (6.36×) | 113.4 → 18.87 (6.01×) |
| 1024×8 I32, axis 0 | 8 | `topk_with_indices` | 89.58 → 6.041 (14.83×) | 90.16 → 6.082 (14.82×) |

The candidate medians were lower in all 88 case/thread comparisons against both baseline runs.
For paired outputs with eight distinct values at `k = 1024`, the three one-thread candidate
medians ranged from 254.2 to 263.5 µs. The three fresh baseline medians ranged from 262.4 to
265.4 µs. Treat this case as approximately even. The indexed path sorts tied rows to preserve
the order of the existing indexed sort.

Run the same benchmark from the repository root. Compare each case's `median` across rounds
using the same shape, operation, input distribution and Rayon thread count. Check each run for
Divan's skipped-bench report.

```sh
for round in 1 2 3; do
  for threads in 1 4; do
    BURN_DEVICE=flex RAYON_NUM_THREADS="$threads" cargo bench --locked -p burn-backend-tests \
      --no-default-features --features std,flex,flex-simd,flex-rayon,bench-disable-alloc \
      --bench reduce_ops -- topk --threads 1 --sample-count 51 --sample-size 1 --timer os --color never
  done
done
```

Those measurements used a two-thirds cutoff. The 511–513 cases measured the middle of the
range at axis length 1024; the full-sort transition was between 682 and 683 for values-only
selection and between 681 and 682 for indexed selection.

### Single-thread allocations

Rerun the benchmark at `RAYON_NUM_THREADS=1` with `bench-disable-alloc` removed from the feature
list to enable Divan's allocator. Both versions completed all 44 cases in a separate run.
These are Divan's median `alloc` count and bytes per timed call, measured on the calling thread.

| Input | `k` | Operation | Allocations | Allocated bytes |
| --- | ---: | --- | ---: | ---: |
| 8×128000 shuffled | 5 | `topk` | 22 → 8 | 4.096 MB → 304 B |
| 8×128000 shuffled | 5 | `topk_with_indices` | 40 → 12 | 16.38 MB → 696 B |
| 8×128000 shuffled | 5 | `argtopk` | 27 → 8 | 12.28 MB → 360 B |
| 8×8192, eight distinct values | 1024 | `topk_with_indices` | 41 → 12 | 1.266 MB → 196.7 KB |

## Historical CPU measurements

These measurements used the earlier heap-based specialization and a standalone harness.

Both versions ran on a 10-core Apple M4 with 16 GiB RAM, macOS 27.3.1 and Rust 1.100.0
(`0ef1bc386`, `aarch64-apple-darwin`). They used the same lockfile and `burn-tensor` release
build options, with default features disabled and `std,flex,rayon,simd` enabled.
The main comparison covered 268 operation/input cases each
with one and four Rayon threads. Shapes, dtypes and result bytes agreed for every case and in
a broader four-thread sweep of 689 cases (31 samples each).

The table shows **baseline → specialization** for four threads. Each pair is **p50/p95 in µs**.
Each case had five warm-ups per round, then 31 timed calls. The run alternated version order
across cases and rounds and pooled three rounds (93 calls, nearest-rank p95). Inputs are
shuffled contiguous F32 rows along the last axis, with I32 indices, unless marked otherwise.

| Input | `k` | `topk` | `topk_with_indices` | `argtopk` |
| --- | ---: | ---: | ---: | ---: |
| `[16, 128]` sliced | 4 | 18.71/19.12 → 2.29/2.38 | 21.42/22.21 → 3.50/3.88 | 24.29/24.54 → 3.29/3.67 |
| `[1024, 8]` I32, axis 0 | 8 | 88.92/93.75 → 6.08/6.25 | 94.00/98.62 → 7.04/7.25 | 133.00/135.83 → 6.54/6.71 |
| `[8, 1024]` | 128 | 93.21/95.46 → 29.58/83.46 | 100.58/103.54 → 35.33/36.75 | 125.04/126.42 → 36.08/37.62 |
| `[8, 1024]` | 129 | 90.96/93.92 → 89.92/92.25 | 104.12/106.71 → 103.17/184.08 | 116.17/123.46 → 115.71/119.79 |
| `[8, 1024]` | 1023 | 99.67/100.79 → 94.62/99.33 | 108.62/114.21 → 102.96/107.96 | 127.04/266.67 → 123.46/127.50 |
| `[8, 8192]` ascending | 64 | 57.00/59.88 → 25.71/26.54 | 124.92/132.67 → 26.75/27.96 | 86.33/88.29 → 25.58/55.25 |
| `[8, 8192]` eight values | 64 | 207.00/213.71 → 46.00/46.33 | 265.96/270.38 → 268.79/285.29 | 263.46/268.54 → 267.79/274.83 |
| `[8, 8192]` eight values | 1024 | 219.58/226.50 → 304.00/325.46 | 275.00/340.00 → 299.88/342.12 | 269.42/280.42 → 301.12/307.96 |
| `[8, 8192]` last row tied | 1024 | 887.79/931.08 → 350.83/475.58 | 998.75/1032.5 → 1518.0/1612.5 | 1124.7/2036.0 → 1719.8/1827.3 |
| `[8, 32768]` transposed | 8 | 1209.1/1615.4 → 58.67/70.88 | 1459.2/1982.1 → 62.42/79.75 | 1542.7/2131.8 → 59.83/76.58 |
| `[32, 32768]` | 1 | 4344.2/6225.5 → 34.75/82.79 | 6058.4/6588.8 → 221.25/244.83 | 5955.7/6922.0 → 201.79/263.71 |
| `[32, 32768]` | 64 | 4415.0/5706.6 → 237.62/273.00 | 5638.9/8121.3 → 221.12/279.29 | 5818.0/6923.8 → 260.25/351.75 |
| `[32, 32768]` | 4096 | 4515.4/5125.1 → 2452.0/2753.4 | 5603.5/7153.6 → 3166.2/4294.0 | 6133.3/7315.4 → 3144.2/3649.2 |
| `[32, 32768]` | 4097 | 4509.7/4977.3 → 4839.6/5440.7 | 5575.4/6273.4 → 5629.0/6572.8 | 6004.8/8532.6 → 5925.4/6865.7 |
| `[8, 128000]` | 5 | 4934.0/7047.9 → 223.67/232.38 | 5854.3/6086.3 → 166.79/227.79 | 6400.0/8390.1 → 213.54/223.04 |

For `[32, 32768]` at `k = 1`, the median speedups were 125.0×, 27.4× and 29.5× in table order.
At `[8, 8192]`, `k = 1024`, full sorting won for all three operations on eight distinct
values. A tied maximum in just the last row added about 52% to paired latency and 53% to
index-only latency. Rounding can introduce ties too. For BF16 `[8, 1024]` at `k = 8`,
paired selection fell back and took 101.1 µs versus 99.0 µs at baseline.

### Thresholds

The cutoff moved from `n / 16` in the initial specialization to `n / 8` (`MIN_HEAP_RATIO = 8`).
Two controls forced selection or the full-sort fallback in the current kernel. The comparison
used shuffled contiguous F32 and I32 rows, all three operations and both pool sizes on
`[16, 128]`, `[8, 1024]`, `[4, 8192]`, `[1, 32768]`, `[8, 32768]` and `[1, 128000]`.
Selection had the lower median in all 72 comparisons at each of `n / 16`, `n / 12` and
`n / 8`, in 68 at `n / 6` and in 56 at `n / 4`. At `n / 8` the smallest speedup was 1.23×.
For I32 `[1, 128000]` with four threads, paired selection took 1,936 µs versus 2,382 µs
for sorting at `k = 16000`, then 2,604 µs versus 2,284 µs at `k = 21333`.

The existing Rayon threshold is 262,144 elements. For F32 `topk(8, -1)` with 1,024 columns,
the four-thread medians at 255, 256 and 257 rows were 211, 91 and 92 µs. With one thread they
were 208, 209 and 210 µs. A separate control restricted parallelism to unit input strides.
Across 81 shuffled transposed cases at or above the threshold, running strided rows in
parallel gave median speedups of 1.89× to 4.00× (four threads, two rounds of 21 calls).
On the eight-value transposed `[8, 32768]` case at `k = 8`, the serial control won
for all three operations.

### Allocations

These are median per-call results on F32 `[32, 32768]` with four threads, from a separate
instrumented build (five traces per round, 15 total). A `GlobalAlloc` wrapper around `System`
recorded allocations, reallocations and frees on all threads from just before cloning the input
handle through return of the `TensorData` outputs. Each reallocation counted as a free and a
new allocation. Peak live bytes include output buffers. Peak scratch uses the same events
with the allocations containing the returned byte slices excluded. The input and the
preallocated event log are outside the trace.

| Operation | `k` | Allocations | Requested bytes | Peak live bytes | Peak scratch bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `topk` | 1 | 21 → 6 | 4,194,916 → 368 | 4,194,700 → 352 | 4,194,572 → 224 |
| `topk_with_indices` | 1 | 72 → 16 | 33,555,628 → 1,072 | 16,777,548 → 784 | 16,777,548 → 528 |
| `argtopk` | 1 | 58 → 11 | 20,972,228 → 720 | 12,583,164 → 576 | 12,583,164 → 448 |
| `topk` | 64 | 21 → 38 | 4,203,736 → 16,624 | 4,203,520 → 9,232 | 4,195,328 → 1,040 |
| `topk_with_indices` | 64 | 72 → 48 | 33,573,016 → 66,608 | 16,777,800 → 33,040 | 16,777,800 → 20,560 |
| `argtopk` | 64 | 58 → 43 | 20,981,048 → 58,192 | 12,583,416 → 24,768 | 12,583,416 → 20,560 |

Median peak live and scratch bytes were equal or lower across both main runs. Per-job heaps
can raise allocation counts, as for values-only `k = 64`. A tie can raise cumulative requests
because Flex discards provisional results and sorts again. For `argtopk` with the last-row
tie above, requests grew from 897,592 to 967,152 bytes and peak scratch fell from 790,776 to
786,608 bytes.

## Historical verification and rerun commands

These results were recorded for the earlier specialization. Rerun the commands below to validate
the current implementation.

All 495 Flex library tests passed, including 11 Top-K tests that also passed in release mode.
Clippy and both `no_std` checks passed. The shared suites passed 41 Top-K tests per release
configuration (Flex, Flex with SIMD, Flex with SIMD and Rayon), including the normally ignored
quantized tests. Run from the repository root with the `wasm32-unknown-unknown` target
installed for Rust 1.100.0.

```sh
export RAYON_NUM_THREADS=4
cargo test --locked -p burn-flex --lib
cargo test --locked -p burn-flex --lib topk
cargo test --locked --release -p burn-flex --lib topk
cargo clippy --locked -p burn-flex --all-targets -- -D warnings
cargo check --locked -p burn-flex --no-default-features
cargo +1.100.0 check --locked -p burn-flex --no-default-features --target wasm32-unknown-unknown

cd crates/burn-backend-tests
topk_tests() {
    cargo test-flex --locked "$@" --test tensor --test autodiff --test tensor_f16 \
        --test reduction_index_dtype --test ir_capture topk -- --include-ignored
}
topk_tests
topk_tests --features flex-simd
topk_tests --features flex-simd,flex-rayon
cd ../..
```

Run `cargo run-checks` from the root for the repository-wide checks.

Separate public API comparisons against the baseline checked shape, dtype and raw result bytes.

- Three overlapping runs matched in 3,792 general cases, 2,616 threshold and tie
  cases and 280 cases with I8 indices. They covered all 12 value dtypes, ranks one through
  three, empty dimensions, non-final axes, views, signed zeros and NaNs. Paired indices were
  distinct and in range. They reconstructed the selected values on finite inputs.
- For each of I32 and I8 indices, 1,800 untied inputs of axis length 128 matched across
  revisions and between the paired and individual operations. Weighted gradients matched with
  and without checkpointing, including ties and widened saved indices. Q8S indices matched
  the corresponding sorts and dequantized values differed from the sorted dequantized inputs
  by less than 0.02 in absolute value.
- In a separate `wasm32-unknown-unknown` release run with `std,flex`, all three operations rejected
  nonempty results on a broadcast `[65537, 65536]` at `k = 1` and `8193`, and returned readable
  empty outputs at `k = 0` along the last axis.

## Reproduce the public API comparison

Use two disposable source trees, one at the baseline commit above and one containing this
implementation. Save this example as `crates/burn-tensor/examples/flex_topk.rs` in both.
It checks each result against its own descending sort and select before timing. Each sample
includes cloning the input handle, running the operation, reading the result and dropping it.

```rust
use burn_tensor::{DType, Device, Int, Tensor, TensorData};
use std::{hint::black_box, time::Instant};

fn measure<T: PartialEq>(name: &str, expected: T, call: impl Fn() -> T) {
    assert!(call() == expected);
    drop(expected);
    for _ in 0..5 {
        drop(black_box(call()));
    }
    let mut times = Vec::with_capacity(31);
    for _ in 0..31 {
        let start = Instant::now();
        drop(black_box(call()));
        times.push(start.elapsed());
    }
    times.sort_unstable();
    println!("{name} p50 {:?} p95 {:?}", times[15], times[29]);
}

fn main() {
    let device = Device::flex();
    let (b, n, k) = (32, 32768, 1);
    let mut data = Vec::with_capacity(b * n);
    for r in 0..b {
        let mut row: Vec<_> = (0..n).collect();
        let mut seed = 0x1234_5678u32.wrapping_add(r as u32);
        for i in (1..n).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            row.swap(i, seed as usize % (i + 1));
        }
        data.extend(row.into_iter().map(|v| v as f32 - n as f32 * 0.5));
    }
    let x = Tensor::<2>::from_data(TensorData::new(data, [b, n]), (&device, DType::F32));
    let prefix = Tensor::<1, Int>::arange(0..k as i64, (&device, DType::I32));
    let values = x.clone().sort_descending(-1).select(1, prefix.clone());
    measure("topk", values.into_data(), || {
        x.clone().topk(k, -1).into_data()
    });
    let (v, i) = x.clone().sort_descending_with_indices(-1);
    let expected = (
        v.select(1, prefix.clone()).into_data(),
        i.select(1, prefix.clone()).into_data(),
    );
    measure("topk_with_indices", expected, || {
        let (v, i) = x.clone().topk_with_indices(k, -1);
        (v.into_data(), i.into_data())
    });
    if k < n {
        let i = x.clone().argsort_descending(-1).select(1, prefix);
        measure("argtopk", i.into_data(), || {
            x.clone().argtopk(k, -1).into_data()
        });
    }
}
```

Run this command in each tree with Rust 1.100.0, using both `RAYON_NUM_THREADS=4` and
`RAYON_NUM_THREADS=1`. The example reports one round. To pool three rounds, print the raw samples
with `println!("{name} {times:?}")` after sorting. Alternate trees and take ranks 47 and 89
from the 93 sorted times for each operation.

```sh
RAYON_NUM_THREADS=4 cargo run --locked --release --no-default-features \
    -p burn-tensor --features std,flex,rayon,simd --example flex_topk
```

- Vary `(b, n, k)` to cross the cutoff, for example `(8, 1024, 128)` and `(8, 1024, 129)`.
  Skip the shuffle for ascending rows. For eight distinct values replace `v as f32` with
  `(v % 8) as f32`. For the last-row tie, set `row[1]` and `row[n - 2]` to `n` after shuffling
  the final row. For BF16, convert the generated `TensorData` with `convert_dtype(DType::BF16)`
  and set the input dtype to `DType::BF16`.
- For sliced inputs, pad each row by one element on each side and use `narrow(1, 1, n)` on
  `[b, n + 2]`. For a transpose, store element `(r, i)` at `i * b + r`, construct `[n, b]` and
  call `swap_dims(0, 1)`. For the I32 case, use that storage directly with `Tensor::<2, Int>`,
  `DType::I32`, `v as i32 - n as i32 / 2` and axis 0 throughout, including the reference selects.
- For the threshold controls, in separate copies of `ops/topk.rs` replace the full-sort guard
  `k > 1 && k > n / MIN_HEAP_RATIO` with `k > 0` to force sorting or `k > 1 && k >= n` to
  allow selection up to `n - 1`. For the parallelism control, add `stride == 1 &&` before
  `inner == 1` in the Rayon guard.

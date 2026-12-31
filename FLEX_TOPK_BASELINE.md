# Flex Top-K baseline · 76544f5

**Frozen on 2026-12-29.** This is the original full-sort implementation at
`76544f561e1023634bace59d631a22e597124c97`. Reuse the two baseline columns for future comparisons.
Keep candidate results in [FLEX_TOPK_OPTIMIZATION.md](FLEX_TOPK_OPTIMIZATION.md).

## Measurement protocol

- Detached checkout of the commit above. The only change was adding the Top-K group to
  [reduce_ops.rs](crates/burn-backend-tests/benches/reduce_ops.rs). Flex inherited the default sort, range construction and select operations.
- Apple M4, 10 CPU cores, 16 GiB, macOS 27.3.1 (26C91), `aarch64-apple-darwin`.
  Rust 1.100.0 (0ef1bc386), LLVM 23.1.5, Divan 0.1.21, Cargo's optimized bench profile.
- One Divan caller. Three rounds, each with a fresh process for one Rayon thread followed by
  a fresh process for four. Each case passed the untimed preflight and ran 51 samples of one
  call each. All 44 cases completed in all six runs, for 13,464 measured calls.
- Each call clones the input handle, executes the public tensor operation and synchronizes the
  device. Input creation, shuffling and casts happen before timing. Allocation profiling is
  disabled. The timer measures latency in the process, excluding compilation and startup.
- F32 inputs, I32 indices, last axis unless specified. Each shuffled case resets
  `StdRng::seed_from_u64(42)` and shuffles each row in sequence. Rows contain a permutation of
  `0..columns`. Tied rows use eight equally frequent values, 0 through 7. Ascending rows use
  the original order. I32 dim 0 uses a single shuffled range of 8,192 elements reshaped to
  1,024 × 8 and converted to I32 before timing.

## Latency per call (µs)

Each triple contains Divan's three reported medians in run order, converted to microseconds.
The baseline for that thread count is the median of the triple. Compare the same shape, input,
operation, k and thread count. Speedup = baseline latency / candidate latency.

| Input | k | Operation | 1 thread, rounds 1–3 | Baseline 1 | 4 threads, rounds 1–3 | Baseline 4 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 256×1024 | 1 | `topk` | 2984, 3021, 3075 | 3021 | 841.4, 838, 836.4 | 838 |
| 256×1024 | 1 | `topk_with_indices` | 3496, 3588, 3578 | 3578 | 1001, 994.6, 1013 | 1001 |
| 256×1024 | 1 | `argtopk` | 3752, 3819, 3869 | 3819 | 1066, 1065, 1062 | 1065 |
| 256×1024 | 8 | `topk` | 2988, 3010, 3048 | 3010 | 838.7, 838.7, 834.6 | 838.7 |
| 256×1024 | 8 | `topk_with_indices` | 3496, 3542, 3574 | 3542 | 990.1, 993.7, 991.8 | 991.8 |
| 256×1024 | 8 | `argtopk` | 3764, 3818, 3846 | 3818 | 1059, 1060, 1060 | 1060 |
| 256×1024 | 128 | `topk` | 3010, 3035, 3098 | 3035 | 865.4, 852.5, 855.3 | 855.3 |
| 256×1024 | 128 | `topk_with_indices` | 3546, 3575, 3616 | 3575 | 1027, 1030, 1035 | 1030 |
| 256×1024 | 128 | `argtopk` | 3788, 3838, 3864 | 3838 | 1083, 1082, 1082 | 1082 |
| 256×1024 | 511 | `topk` | 3075, 3098, 3164 | 3098 | 927.2, 915.9, 918.7 | 918.7 |
| 256×1024 | 511 | `topk_with_indices` | 3661, 3706, 3724 | 3706 | 1149, 1156, 1315 | 1156 |
| 256×1024 | 511 | `argtopk` | 3864, 3898, 3925 | 3898 | 1150, 1147, 1143 | 1147 |
| 256×1024 | 512 | `topk` | 3075, 3097, 3162 | 3097 | 929.8, 918.4, 920.9 | 920.9 |
| 256×1024 | 512 | `topk_with_indices` | 3653, 3704, 3722 | 3704 | 1153, 1154, 1305 | 1154 |
| 256×1024 | 512 | `argtopk` | 3842, 3914, 3919 | 3914 | 1153, 1150, 1145 | 1150 |
| 256×1024 | 513 | `topk` | 3072, 3098, 3158 | 3098 | 926.9, 924.4, 917 | 924.4 |
| 256×1024 | 513 | `topk_with_indices` | 3660, 3709, 3719 | 3709 | 1161, 1161, 1169 | 1161 |
| 256×1024 | 513 | `argtopk` | 3845, 3942, 3924 | 3924 | 1149, 1149, 1145 | 1149 |
| 256×1024 | 1023 | `topk` | 3162, 3181, 3214 | 3181 | 1005, 1004, 1005 | 1005 |
| 256×1024 | 1023 | `topk_with_indices` | 3820, 3872, 3888 | 3872 | 1331, 1326, 1517 | 1331 |
| 256×1024 | 1023 | `argtopk` | 3924, 4001, 4026 | 4001 | 1234, 1236, 1228 | 1234 |
| 8×8192 | 1 | `topk` | 864.9, 871.7, 880.8 | 871.7 | 878, 879.7, 883.8 | 879.7 |
| 8×8192 | 1 | `topk_with_indices` | 967, 980.5, 970.4 | 970.4 | 972.9, 987.4, 980.8 | 980.8 |
| 8×8192 | 1 | `argtopk` | 1066, 1103, 1120 | 1103 | 1101, 1096, 1116 | 1101 |
| 8×8192 | 64 | `topk` | 867.9, 857.2, 880.9 | 867.9 | 874.9, 876.4, 865.6 | 874.9 |
| 8×8192 | 64 | `topk_with_indices` | 968.5, 980.8, 969.1 | 969.1 | 969.5, 997.2, 978.4 | 978.4 |
| 8×8192 | 64 | `argtopk` | 1071, 1104, 1118 | 1104 | 1103, 1097, 1119 | 1103 |
| 8×8192 | 1024 | `topk` | 870.1, 867.5, 887.1 | 870.1 | 879.5, 879.8, 873.5 | 879.5 |
| 8×8192 | 1024 | `topk_with_indices` | 979.9, 992.8, 979.1 | 979.9 | 978.2, 1008, 988.7 | 988.7 |
| 8×8192 | 1024 | `argtopk` | 1080, 1109, 1122 | 1109 | 1110, 1102, 1124 | 1110 |
| 8×128000 | 5 | `topk` | 16530, 16820, 16770 | 16770 | 4509, 4505, 4506 | 4506 |
| 8×128000 | 5 | `topk_with_indices` | 19440, 19670, 19680 | 19670 | 5627, 5640, 5657 | 5640 |
| 8×128000 | 5 | `argtopk` | 22290, 22530, 22740 | 22530 | 6151, 6176, 6160 | 6160 |
| 8×8192 tied | 1 | `topk` | 192, 193.9, 194.2 | 193.9 | 193.9, 194.3, 194.6 | 194.3 |
| 8×8192 tied | 1 | `topk_with_indices` | 247.6, 252.2, 252.1 | 252.1 | 253.4, 254.9, 257.5 | 254.9 |
| 8×8192 tied | 1 | `argtopk` | 247.4, 254.6, 255.1 | 254.6 | 255.7, 254, 253.9 | 254 |
| 8×8192 tied | 64 | `topk` | 186.2, 190.7, 194.8 | 190.7 | 194.7, 195.3, 194.6 | 194.7 |
| 8×8192 tied | 64 | `topk_with_indices` | 250.2, 250.3, 253.4 | 250.3 | 255.2, 256.3, 255.9 | 255.9 |
| 8×8192 tied | 64 | `argtopk` | 249.6, 254.8, 255 | 254.8 | 255.2, 254.7, 255.4 | 255.2 |
| 8×8192 tied | 1024 | `topk` | 199.1, 199.7, 199.8 | 199.7 | 198.5, 200.3, 199.9 | 199.9 |
| 8×8192 tied | 1024 | `topk_with_indices` | 264, 263.6, 264.4 | 264 | 264.5, 266.4, 267 | 266.4 |
| 8×8192 tied | 1024 | `argtopk` | 257.8, 260, 260 | 260 | 260.1, 259.3, 260 | 260 |
| 8×8192 ascending | 64 | `topk_with_indices` | 110.2, 119.5, 119.1 | 119.1 | 111.6, 113.4, 116.2 | 113.4 |
| 1024×8 I32 dim 0 | 8 | `topk_with_indices` | 82.04, 89.58, 90.33 | 89.58 | 89.66, 90.62, 90.16 | 90.16 |

## Run identity

SHA-256 checksums for the files used in the measurement

```text
29c2efde88c7b89fffedb8ccccc024d0fc4ca779357ecc3febb945d579c44173  Cargo.lock
c80a58257fe3866e6d7ae084ad84f3756c9b0f45acb1c490923042bc864f49a1  crates/burn-backend-tests/benches/reduce_ops.rs
b2462341684c677a03af658406e868084bda612dccc1031d5a2419d0ab1ec713  crates/burn-backend-tests/benches/common/mod.rs
```

The equivalent Cargo invocation from the repository root is shown below. The recorded run
built once with `--no-run` and invoked that executable directly with `--bench` and the same
Divan arguments in each process. Use this protocol on candidate checkouts only.

```sh
for round in 1 2 3; do
  for threads in 1 4; do
    RAYON_NUM_THREADS="$threads" cargo bench --locked -p burn-backend-tests \
      --no-default-features --features std,flex,flex-simd,flex-rayon,bench-disable-alloc \
      --bench reduce_ops -- topk --threads 1 --sample-count 51 --sample-size 1 --timer os --color never
  done
done
```

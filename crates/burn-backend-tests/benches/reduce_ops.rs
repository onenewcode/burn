//! Benchmarks for reduction operations.
//!
//! Run with:
//! ```bash
//! # From crates/burn-backend-tests, filter to Top-K and measure latency.
//! RAYON_NUM_THREADS=4 cargo bench-flex --features flex-simd,flex-rayon,bench-disable-alloc \
//!     --bench reduce_ops -- topk --threads 1 --sample-count 51 --sample-size 1 --timer os
//! Compare each operation with its `*_full_sort` reference at the same shape and k.
//! Omit `bench-disable-alloc` in a separate single-thread run to measure allocations.
//! ```

#[path = "common/mod.rs"]
mod common;
use common::BencherExt;

use burn_tensor::{FloatDType, Tensor, TensorData};
use divan::Bencher;

#[cfg(not(feature = "bench-disable-alloc"))]
#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    println!("Reduction ops Benchmarks");
    println!();
    divan::main();
    common::report_failures();
}

fn make_tensor_1d(size: usize) -> Tensor<1> {
    let data: Vec<f32> = (0..size).map(|i| (i % 1000) as f32 / 1000.0).collect();
    Tensor::from_data(TensorData::new(data, [size]), &Default::default())
}

fn make_tensor_2d(rows: usize, cols: usize) -> Tensor<2> {
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (i % 1000) as f32 / 1000.0)
        .collect();
    Tensor::from_data(TensorData::new(data, [rows, cols]), &Default::default())
}

fn make_tensor_3d(d0: usize, d1: usize, d2: usize) -> Tensor<3> {
    let size = d0 * d1 * d2;
    let data: Vec<f32> = (0..size).map(|i| (i % 1000) as f32 / 1000.0).collect();
    Tensor::from_data(TensorData::new(data, [d0, d1, d2]), &Default::default())
}

macro_rules! bench_backend {
    ($mod_name:ident, $backend_name:literal) => {
        #[divan::bench_group(name = $backend_name)]
        mod $mod_name {
            use super::*;

            // Sum all elements
            #[divan::bench_group(name = "sum")]
            mod sum {
                use super::*;

                #[divan::bench]
                fn s_1k(bencher: Bencher) {
                    let t = make_tensor_1d(1024);
                    bencher.bench_synced(|| t.clone().sum());
                }

                #[divan::bench]
                fn s_64k(bencher: Bencher) {
                    let t = make_tensor_1d(64 * 1024);
                    bencher.bench_synced(|| t.clone().sum());
                }

                #[divan::bench]
                fn s_1m(bencher: Bencher) {
                    let t = make_tensor_1d(1024 * 1024);
                    bencher.bench_synced(|| t.clone().sum());
                }
            }

            // Sum along dimension
            #[divan::bench_group(name = "sum_dim")]
            mod sum_dim {
                use super::*;

                #[divan::bench]
                fn s_256x256_dim0(bencher: Bencher) {
                    let t = make_tensor_2d(256, 256);
                    bencher.bench_synced(|| t.clone().sum_dim(0));
                }

                #[divan::bench]
                fn s_256x256_dim1(bencher: Bencher) {
                    let t = make_tensor_2d(256, 256);
                    bencher.bench_synced(|| t.clone().sum_dim(1));
                }

                #[divan::bench]
                fn s_1024x1024_dim0(bencher: Bencher) {
                    let t = make_tensor_2d(1024, 1024);
                    bencher.bench_synced(|| t.clone().sum_dim(0));
                }

                #[divan::bench]
                fn s_1024x1024_dim1(bencher: Bencher) {
                    let t = make_tensor_2d(1024, 1024);
                    bencher.bench_synced(|| t.clone().sum_dim(1));
                }

                // Short rows: per-row overhead dominates.
                #[divan::bench]
                fn s_1mx16_dim1(bencher: Bencher) {
                    let t = make_tensor_2d(1024 * 1024, 16);
                    bencher.bench_synced(|| t.clone().sum_dim(1));
                }
            }

            // Mean along dimension
            #[divan::bench_group(name = "mean_dim")]
            mod mean_dim {
                use super::*;

                #[divan::bench]
                fn s_256x256_dim1(bencher: Bencher) {
                    let t = make_tensor_2d(256, 256);
                    bencher.bench_synced(|| t.clone().mean_dim(1));
                }

                #[divan::bench]
                fn s_1024x1024_dim1(bencher: Bencher) {
                    let t = make_tensor_2d(1024, 1024);
                    bencher.bench_synced(|| t.clone().mean_dim(1));
                }
            }

            // Argmax
            #[divan::bench_group(name = "argmax")]
            mod argmax {
                use super::*;

                #[divan::bench]
                fn s_1k(bencher: Bencher) {
                    let t = make_tensor_1d(1024);
                    bencher.bench_synced(|| t.clone().argmax(0));
                }

                #[divan::bench]
                fn s_256x256_dim1(bencher: Bencher) {
                    let t = make_tensor_2d(256, 256);
                    bencher.bench_synced(|| t.clone().argmax(1));
                }

                #[divan::bench]
                fn s_1024x1024_dim1(bencher: Bencher) {
                    let t = make_tensor_2d(1024, 1024);
                    bencher.bench_synced(|| t.clone().argmax(1));
                }
            }

            #[divan::bench_group(name = "topk")]
            mod topk {
                use super::*;
                use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

                // (rows, columns, k), including medium and nearly full prefixes.
                const CASES: &[(usize, usize, usize)] = &[
                    (256, 1024, 1),
                    (256, 1024, 8),
                    (256, 1024, 128),
                    (256, 1024, 511),
                    (256, 1024, 512),
                    (256, 1024, 513),
                    (256, 1024, 681),
                    (256, 1024, 682),
                    (256, 1024, 683),
                    (256, 1024, 767),
                    (256, 1024, 768),
                    (256, 1024, 769),
                    (256, 1024, 1023),
                    (8, 8192, 1),
                    (8, 8192, 64),
                    (8, 8192, 1024),
                    (8, 128000, 5),
                ];

                fn shuffled(rows: usize, cols: usize, distinct: usize) -> Tensor<2> {
                    let mut rng = StdRng::seed_from_u64(42);
                    let mut data: Vec<_> =
                        (0..rows * cols).map(|i| (i % distinct) as f32).collect();
                    for row in data.chunks_exact_mut(cols) {
                        row.shuffle(&mut rng);
                    }
                    Tensor::from_data(TensorData::new(data, [rows, cols]), &Default::default())
                }

                #[divan::bench(args = CASES)]
                fn values(bencher: Bencher, (rows, cols, k): (usize, usize, usize)) {
                    let t = shuffled(rows, cols, cols);
                    bencher.bench_synced(|| t.clone().topk(k, 1));
                }

                #[divan::bench(args = CASES)]
                fn with_indices(bencher: Bencher, (rows, cols, k): (usize, usize, usize)) {
                    let t = shuffled(rows, cols, cols);
                    bencher.bench_synced(|| t.clone().topk_with_indices(k, 1));
                }

                #[divan::bench(args = CASES)]
                fn indices(bencher: Bencher, (rows, cols, k): (usize, usize, usize)) {
                    let t = shuffled(rows, cols, cols);
                    bencher.bench_synced(|| t.clone().argtopk(k, 1));
                }

                // Include range construction and selection, matching the default
                // backend implementations before Flex specialized these operations.
                fn ranks(k: usize) -> Tensor<1, burn_tensor::Int> {
                    Tensor::arange(0..k as i64, &Default::default())
                }

                #[divan::bench(args = CASES)]
                fn values_full_sort(bencher: Bencher, (rows, cols, k): (usize, usize, usize)) {
                    let t = shuffled(rows, cols, cols);
                    bencher.bench_synced(|| {
                        let ranks = ranks(k);
                        t.clone().sort_descending(1).select(1, ranks)
                    });
                }

                #[divan::bench(args = CASES)]
                fn with_indices_full_sort(
                    bencher: Bencher,
                    (rows, cols, k): (usize, usize, usize),
                ) {
                    let t = shuffled(rows, cols, cols);
                    bencher.bench_synced(|| {
                        let ranks = ranks(k);
                        let (values, indices) = t.clone().sort_descending_with_indices(1);
                        (values.select(1, ranks.clone()), indices.select(1, ranks))
                    });
                }

                #[divan::bench(args = CASES)]
                fn indices_full_sort(bencher: Bencher, (rows, cols, k): (usize, usize, usize)) {
                    let t = shuffled(rows, cols, cols);
                    bencher.bench_synced(|| {
                        let ranks = ranks(k);
                        t.clone().argsort_descending(1).select(1, ranks)
                    });
                }

                #[divan::bench(args = CASES)]
                fn with_indices_backward(bencher: Bencher, (rows, cols, k): (usize, usize, usize)) {
                    let t = shuffled(rows, cols, cols).autodiff().require_grad();
                    bencher.bench_synced(|| {
                        let (values, indices) = t.clone().topk_with_indices(k, 1);
                        (values.backward(), indices)
                    });
                }

                #[divan::bench(args = CASES)]
                fn with_indices_backward_full_sort(
                    bencher: Bencher,
                    (rows, cols, k): (usize, usize, usize),
                ) {
                    let t = shuffled(rows, cols, cols).autodiff().require_grad();
                    bencher.bench_synced(|| {
                        let ranks = Tensor::<1, burn_tensor::Int>::arange(0..k as i64, &t.device());
                        let (values, indices) = t.clone().sort_descending_with_indices(1);
                        let values = values.select(1, ranks.clone());
                        let indices = indices.select(1, ranks);
                        (values.backward(), indices)
                    });
                }

                const TIED_K: &[usize] = &[1, 64, 1024, 4096];

                #[divan::bench(args = TIED_K)]
                fn values_with_ties(bencher: Bencher, k: usize) {
                    let t = shuffled(8, 8192, 8);
                    bencher.bench_synced(|| t.clone().topk(k, 1));
                }

                #[divan::bench(args = TIED_K)]
                fn with_ties(bencher: Bencher, k: usize) {
                    let t = shuffled(8, 8192, 8);
                    bencher.bench_synced(|| t.clone().topk_with_indices(k, 1));
                }

                #[divan::bench(args = TIED_K)]
                fn indices_with_ties(bencher: Bencher, k: usize) {
                    let t = shuffled(8, 8192, 8);
                    bencher.bench_synced(|| t.clone().argtopk(k, 1));
                }

                #[divan::bench]
                fn int_dim0(bencher: Bencher) {
                    let t = shuffled(1, 8192, 8192).reshape([1024, 8]).int();
                    bencher.bench_synced(|| t.clone().topk_with_indices(8, 0));
                }

                #[divan::bench]
                fn ascending(bencher: Bencher) {
                    let data = (0..8 * 8192).map(|i| (i % 8192) as f32).collect();
                    let t = Tensor::<2>::from_data(
                        TensorData::new(data, [8, 8192]),
                        &Default::default(),
                    );
                    bencher.bench_synced(|| t.clone().topk_with_indices(64, 1));
                }
            }

            // Sum on transposed (non-contiguous)
            #[divan::bench_group(name = "sum_transposed")]
            mod sum_transposed {
                use super::*;

                #[divan::bench]
                fn s_256x256(bencher: Bencher) {
                    let t = make_tensor_2d(256, 256).transpose();
                    bencher.bench_synced(|| t.clone().sum());
                }

                #[divan::bench]
                fn s_1024x1024(bencher: Bencher) {
                    let t = make_tensor_2d(1024, 1024).transpose();
                    bencher.bench_synced(|| t.clone().sum());
                }
            }

            // Sum_dim on transposed tensor (tests dim_stride=1 optimization)
            #[divan::bench_group(name = "sum_dim_transposed")]
            mod sum_dim_transposed {
                use super::*;

                #[divan::bench]
                fn s_256x256_dim0(bencher: Bencher) {
                    let t = make_tensor_2d(256, 256).transpose();
                    bencher.bench_synced(|| t.clone().sum_dim(0));
                }

                #[divan::bench]
                fn s_1024x1024_dim0(bencher: Bencher) {
                    let t = make_tensor_2d(1024, 1024).transpose();
                    bencher.bench_synced(|| t.clone().sum_dim(0));
                }
            }

            // 3D reductions (batch-like)
            #[divan::bench_group(name = "sum_3d")]
            mod sum_3d {
                use super::*;

                #[divan::bench]
                fn s_batch32_256x256_dim2(bencher: Bencher) {
                    let t = make_tensor_3d(32, 256, 256);
                    bencher.bench_synced(|| t.clone().sum_dim(2));
                }

                #[divan::bench]
                fn s_batch32_256x256_dim1(bencher: Bencher) {
                    let t = make_tensor_3d(32, 256, 256);
                    bencher.bench_synced(|| t.clone().sum_dim(1));
                }
            }
        }
    };
}

bench_backend!(backend, "backend");

// ============================================================================
// f16 mean benches
//
// These exercise the half-precision mean / mean_dim fast path. Each tensor
// is cast to f16 once during setup so the bench measures only the reduction,
// not the cast. Sizes mirror the f32 sum_dim / mean_dim groups so before/after
// numbers can be compared apples-to-apples.
// ============================================================================

#[divan::bench_group(name = "f16")]
mod f16 {
    use super::*;

    fn make_f16_2d(rows: usize, cols: usize) -> Tensor<2> {
        make_tensor_2d(rows, cols).cast(FloatDType::F16)
    }

    fn make_f16_3d(d0: usize, d1: usize, d2: usize) -> Tensor<3> {
        make_tensor_3d(d0, d1, d2).cast(FloatDType::F16)
    }

    #[divan::bench_group(name = "mean")]
    mod mean {
        use super::*;

        #[divan::bench]
        fn s_64k(bencher: Bencher) {
            let t = make_f16_2d(256, 256);
            bencher.bench_synced(|| t.clone().mean());
        }

        #[divan::bench]
        fn s_1m(bencher: Bencher) {
            let t = make_f16_2d(1024, 1024);
            bencher.bench_synced(|| t.clone().mean());
        }
    }

    #[divan::bench_group(name = "mean_dim")]
    mod mean_dim {
        use super::*;

        // Last-dim path (sum_rows_f32)
        #[divan::bench]
        fn s_256x256_dim1(bencher: Bencher) {
            let t = make_f16_2d(256, 256);
            bencher.bench_synced(|| t.clone().mean_dim(1));
        }

        #[divan::bench]
        fn s_1024x1024_dim1(bencher: Bencher) {
            let t = make_f16_2d(1024, 1024);
            bencher.bench_synced(|| t.clone().mean_dim(1));
        }

        // First-dim path (scatter_add_f32)
        #[divan::bench]
        fn s_256x256_dim0(bencher: Bencher) {
            let t = make_f16_2d(256, 256);
            bencher.bench_synced(|| t.clone().mean_dim(0));
        }

        #[divan::bench]
        fn s_1024x1024_dim0(bencher: Bencher) {
            let t = make_f16_2d(1024, 1024);
            bencher.bench_synced(|| t.clone().mean_dim(0));
        }

        // Middle-dim path (scatter_add_batched)
        #[divan::bench]
        fn s_batch32_256x256_dim1(bencher: Bencher) {
            let t = make_f16_3d(32, 256, 256);
            bencher.bench_synced(|| t.clone().mean_dim(1));
        }
    }
}

//! Top-K operator benchmarks using published LLM vocabulary and expert counts.
//!
//! Model revisions and configuration fields are recorded in FLEX_TOPK_OPTIMIZATION.md.
//! Batch/token counts and synthetic scores are benchmark parameters. These benchmarks
//! measure forward selection, without model execution or autodiff.

#[path = "common/mod.rs"]
mod common;

use burn_tensor::{Device, Element, Int, Tensor, TensorData, bf16};
use common::BencherExt;
use divan::Bencher;
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[cfg(not(feature = "bench-disable-alloc"))]
#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

// (published model id, config.json vocab_size, benchmark k).
// The values are copied from the model repositories linked in FLEX_TOPK_OPTIMIZATION.md.
// k is an explicit benchmark input because decoding policy is not part of model config.json.
const VOCABULARIES: &[(&str, usize, usize)] = &[
    ("Qwen3.5-0.8B", 248_320, 20),
    ("Qwen3.5-2B", 248_320, 20),
    ("Qwen3.5-4B", 248_320, 20),
    ("Qwen3.5-9B", 248_320, 20),
    ("Qwen3.5-27B", 248_320, 20),
    ("Qwen3.5-35B-A3B", 248_320, 20),
    ("Qwen3.5-122B-A10B", 248_320, 20),
    ("Qwen3.5-397B-A17B", 248_320, 20),
    ("Qwen3.8-27B", 248_320, 20),
    ("Qwen3.8-Flash-Next", 248_320, 20),
    ("Gemma4-E2B-it", 262_144, 20),
    ("Gemma4-E4B-it", 262_144, 20),
    ("Gemma4-12B-it", 262_144, 20),
    ("Gemma4-26B-A4B-it", 262_144, 20),
    ("Gemma4-31B-it", 262_144, 20),
    ("gpt-oss-20b", 201_088, 20),
    ("gpt-oss-120b", 201_088, 20),
    ("DeepSeek-V3.2", 129_280, 20),
    ("GLM-4.7", 151_552, 20),
    ("GLM-4.7-Flash", 154_880, 20),
    ("Kimi-K2.5", 163_840, 20),
];

// (published model id, routed experts, model-config experts-per-token field).
// DeepSeek's case covers only the final selection dimension. Grouped routing and score correction
// are outside this operator benchmark. GPT-OSS uses `experts_per_token`, Gemma 4 uses
// `top_k_experts`, and the other listed MoE models use `num_experts_per_tok`.
const ROUTERS: &[(&str, usize, usize)] = &[
    ("gpt-oss-20b", 32, 4),
    ("gpt-oss-120b", 128, 4),
    ("Qwen3.5-35B-A3B", 256, 8),
    ("Qwen3.5-122B-A10B", 256, 8),
    ("Qwen3.5-397B-A17B", 512, 10),
    ("Qwen3.8-Flash-Next", 512, 10),
    ("Gemma4-26B-A4B-it", 128, 8),
    ("DeepSeek-V3.2", 256, 8),
    ("GLM-4.7", 160, 8),
    ("GLM-4.7-Flash", 64, 4),
    ("Kimi-K2.5", 384, 8),
];

fn main() {
    divan::main();
    common::report_failures();
}

// Seeded normal scores avoid the unique integer permutations in reduce_ops.
// BF16 rounds the same F32 data and exposes ties from reduced precision.
fn scores<E: Element>(rows: usize, cols: usize) -> Tensor<2> {
    let mut rng = StdRng::seed_from_u64(42);
    let len = rows * cols;
    let mut data = Vec::with_capacity(len + 1);
    for _ in 0..len.div_ceil(2) {
        let radius = (-2.0 * rng.random_range(f32::MIN_POSITIVE..1.0).ln()).sqrt();
        let angle = core::f32::consts::TAU * rng.random::<f32>();
        data.extend([radius * angle.cos(), radius * angle.sin()]);
    }
    data.truncate(len);
    let data = TensorData::new(data, [rows, cols]).convert_dtype(E::dtype());
    Tensor::from_data(data, (&Device::default(), E::dtype()))
}

// Batch 1 is single-request decode; batch 32 is an explicitly chosen serving load.
// F32 matches generation paths that promote logits. BF16 is a sensitivity case.
#[divan::bench(types = [f32, bf16], consts = [1, 32], args = VOCABULARIES)]
fn decode<E: Element, const BATCH: usize>(
    bencher: Bencher,
    (_models, vocab, k): (&str, usize, usize),
) {
    let t = scores::<E>(BATCH, vocab);
    bencher.bench_synced(|| t.clone().topk(k, 1));
}

#[divan::bench(types = [f32, bf16], consts = [1, 32], args = VOCABULARIES)]
fn decode_full_sort<E: Element, const BATCH: usize>(
    bencher: Bencher,
    (_models, vocab, k): (&str, usize, usize),
) {
    let t = scores::<E>(BATCH, vocab);
    bencher.bench_synced(|| {
        let ranks = Tensor::<1, Int>::arange(0..k as i64, &t.device());
        t.clone().sort_descending(1).select(1, ranks)
    });
}

// TOKENS = batch * sequence length for this routing invocation.
// These token counts are workload choices, independent of model configuration.
#[divan::bench(types = [f32, bf16], consts = [1, 256, 2048], args = ROUTERS)]
fn routing<E: Element, const TOKENS: usize>(
    bencher: Bencher,
    (_models, experts, k): (&str, usize, usize),
) {
    let t = scores::<E>(TOKENS, experts);
    bencher.bench_synced(|| t.clone().topk_with_indices(k, 1));
}

#[divan::bench(types = [f32, bf16], consts = [1, 256, 2048], args = ROUTERS)]
fn routing_full_sort<E: Element, const TOKENS: usize>(
    bencher: Bencher,
    (_models, experts, k): (&str, usize, usize),
) {
    let t = scores::<E>(TOKENS, experts);
    bencher.bench_synced(|| {
        let ranks = Tensor::<1, Int>::arange(0..k as i64, &t.device());
        let (values, indices) = t.clone().sort_descending_with_indices(1);
        (values.select(1, ranks.clone()), indices.select(1, ranks))
    });
}

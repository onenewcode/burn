//! Top-k selection in logical row order, including strided and broadcast views.

use alloc::{vec, vec::Vec};
use burn_backend::{DType, Element, IntDType};
use burn_std::{Shape, bf16, f16};
use core::{cmp::Reverse, convert::identity};
use num_traits::{PrimInt, Signed};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::{FlexTensor, Layout, layout::slice_base_offset, tensor::zeroed_bytes};

pub(super) fn topk(tensor: FlexTensor, dim: usize, k: usize) -> FlexTensor {
    let layout = output_layout(tensor.layout().shape(), dim, k);
    let mut values = zeroed_bytes(layout.num_elements(), tensor.dtype());
    select(&tensor, dim, k, &mut values, &mut []);
    FlexTensor::new(values, layout, tensor.dtype())
}

pub(super) fn argtopk(tensor: FlexTensor, dim: usize, k: usize, dtype: IntDType) -> FlexTensor {
    let layout = output_layout(tensor.layout().shape(), dim, k);
    let mut indices = zeroed_bytes(layout.num_elements(), dtype.into());
    select(&tensor, dim, k, &mut [], &mut indices);
    FlexTensor::new(indices, layout, dtype.into())
}

pub(super) fn topk_with_indices(
    tensor: FlexTensor,
    dim: usize,
    k: usize,
    dtype: IntDType,
) -> (FlexTensor, FlexTensor) {
    let layout = output_layout(tensor.layout().shape(), dim, k);
    let mut values = zeroed_bytes(layout.num_elements(), tensor.dtype());
    let mut indices = zeroed_bytes(layout.num_elements(), dtype.into());
    select(&tensor, dim, k, &mut values, &mut indices);
    (
        FlexTensor::new(values, layout.clone(), tensor.dtype()),
        FlexTensor::new(indices, layout, dtype.into()),
    )
}

fn output_layout(shape: &Shape, dim: usize, k: usize) -> Layout {
    let empty = super::sort::validate_sort_args(shape, dim) || k == 0;
    let n = shape[dim];
    assert!(k <= n, "topk: k={k} exceeds dimension {dim} of size {n}");
    let mut output = shape.clone();
    output[dim] = k;
    // A broadcast may overflow the logical length even when its storage fits.
    let (dims, kind) = if empty {
        (&output, "output")
    } else {
        (shape, "input")
    };
    dims.iter()
        .copied()
        .try_fold(1, usize::checked_mul)
        .unwrap_or_else(|| panic!("topk: {kind} element count overflows usize for {dims}"));
    // A leading zero may leave an unrepresentable stride, which is never used.
    if empty
        && output
            .iter()
            .rev()
            .copied()
            .try_fold(1, usize::checked_mul)
            .is_none()
    {
        return Layout::new(output, vec![0; shape.num_dims()], 0);
    }
    Layout::contiguous(output)
}

fn select(tensor: &FlexTensor, dim: usize, k: usize, values: &mut [u8], indices: &mut [u8]) {
    if values.is_empty() && indices.is_empty() {
        return;
    }
    macro_rules! typed {
        ($elem:ty) => {
            typed!($elem, identity, identity)
        };
        ($elem:ty, $key:expr, $decode:expr) => {
            select_typed::<$elem, _>(tensor, dim, k, values, indices, $key, $decode)
        };
    }
    let key = |v: f32| float_key(v.to_bits() as i32);
    let float = |key: i32| f32::from_bits(float_key(key) as u32);
    match tensor.dtype() {
        DType::F32 => typed!(f32, key, float),
        DType::F64 => typed!(
            f64,
            |v| float_key(v.to_bits() as i64),
            |key| f64::from_bits(float_key(key) as u64)
        ),
        // Match the widen/sort/narrow round trip for half-precision NaNs.
        DType::F16 => typed!(f16, |v| key(v.to_f32()), |k| f16::from_f32(float(k))),
        DType::BF16 => typed!(bf16, |v| key(v.to_f32()), |k| bf16::from_f32(float(k))),
        DType::I64 => typed!(i64),
        DType::I32 => typed!(i32),
        DType::I16 => typed!(i16),
        DType::I8 => typed!(i8),
        DType::U64 => typed!(u64),
        DType::U32 => typed!(u32),
        DType::U16 => typed!(u16),
        DType::U8 => typed!(u8),
        dt => panic!("topk: unsupported dtype {dt:?}"),
    }
}

/// Reversible signed key used by total_cmp, including signed zeros and NaNs.
fn float_key<T: PrimInt + Signed>(bits: T) -> T {
    if bits.is_negative() {
        bits ^ T::max_value()
    } else {
        bits
    }
}

// Store coordinates directly at the requested width, including on 32-bit hosts.
fn write_index(dst: &mut [u8], index: usize) {
    match dst.len() {
        1 => dst[0] = index as u8,
        2 => dst.copy_from_slice(&(index as u16).to_ne_bytes()),
        4 => dst.copy_from_slice(&(index as u32).to_ne_bytes()),
        8 => dst.copy_from_slice(&(index as u64).to_ne_bytes()),
        _ => unreachable!(),
    }
}

// Reuse a single buffer per worker. Match the element type of each unstable
// sort so a full row sort reproduces its permutation of tied coordinates.
enum Scratch<T> {
    Values(Vec<T>),
    Indices(Vec<usize>),
    Pairs(Vec<(usize, T)>),
}

fn select_typed<E: Element + bytemuck::Pod, T: Ord + Copy>(
    tensor: &FlexTensor,
    dim: usize,
    k: usize,
    values: &mut [u8],
    indices: &mut [u8],
    key: impl Fn(E) -> T + Sync,
    decode: impl Fn(T) -> E + Sync,
) {
    let indices_only = values.is_empty();
    let values: &mut [E] = if indices_only {
        &mut []
    } else {
        bytemuck::cast_slice_mut(values)
    };
    let layout = tensor.layout();
    let shape = layout.shape();
    let n = shape[dim];
    let inner: usize = shape[dim + 1..].iter().product();
    let outer: usize = shape[..dim].iter().product();
    let block_size = k * inner;
    let index_size = indices.len() / (block_size * outer);
    let stride = layout.strides()[dim];
    let data = tensor.storage::<E>();
    let contiguous = layout.is_contiguous();
    let indexed = !indices.is_empty();
    // Rank-one sort_with_indices uses the same permutation as argsort.
    let init = || match (indexed, indices_only || shape.num_dims() == 1) {
        (false, _) => Scratch::Values(Vec::new()),
        (true, true) => Scratch::Indices(Vec::new()),
        (true, false) => Scratch::Pairs(Vec::new()),
    };
    let run = |scratch: &mut Scratch<T>, block: usize, vals: &mut [E], idx: &mut [u8]| {
        for column in 0..inner {
            let offset = if contiguous {
                (block * n * inner + column) as isize
            } else {
                slice_base_offset(block * inner + column, shape, layout.strides(), dim)
            };
            let base = layout.start_offset() as isize + offset;
            let read = |i: usize| key(data[(base + i as isize * stride) as usize]);
            if stride == 0 && !indexed {
                let value = decode(read(0));
                for rank in 0..k {
                    vals[rank * inner + column] = value;
                }
                continue;
            }
            let row = (stride == 1).then(|| &data[base as usize..][..n]);
            scratch.select(row, &key, n, k, read, |rank, i, value| {
                let pos = rank * inner + column;
                if !indices_only {
                    vals[pos] = decode(value);
                }
                if indexed {
                    let start = pos * index_size;
                    write_index(&mut idx[start..start + index_size], i);
                }
            });
        }
    };
    #[cfg(feature = "rayon")]
    if outer > 1
        && layout.num_elements() >= super::PARALLEL_THRESHOLD
        && rayon::current_num_threads() > 1
    {
        return par_blocks(values, outer)
            .zip(par_blocks(indices, outer))
            .enumerate()
            .for_each_init(init, |buf, (b, (v, i))| run(buf, b, v, i));
    }
    let mut scratch = init();
    let mut vals = values.chunks_mut(block_size);
    let mut idx = indices.chunks_mut((block_size * index_size).max(1));
    for block in 0..outer {
        let values = vals.next().unwrap_or_default();
        let indices = idx.next().unwrap_or_default();
        run(&mut scratch, block, values, indices);
    }
}

impl<T: Ord + Copy> Scratch<T> {
    fn select<E: Copy>(
        &mut self,
        contiguous: Option<&[E]>,
        key: impl Fn(E) -> T + Copy,
        n: usize,
        k: usize,
        read: impl Fn(usize) -> T + Copy,
        mut write: impl FnMut(usize, usize, T),
    ) {
        let indexed = !matches!(self, Self::Values(_));
        // Retain one extra key to detect ties across the cutoff for indexed outputs.
        let keep = k + usize::from(indexed);
        // Partition only when it can discard at least a third of the row.
        let mut partition = k > 1 && n >= keep + keep.div_ceil(2);
        if k == 1 {
            let best = match contiguous {
                Some(row) => top1(row.iter().copied().map(key), indexed),
                None => top1((0..n).map(read), indexed),
            };
            if let Some((i, value)) = best {
                write(0, i, value);
                return;
            }
        } else if let Some(row) = contiguous {
            // Strict order lets us take either end without resolving ties.
            let keys = row.iter().copied().map(key);
            let ascending = keys.clone().is_sorted_by(|a, b| a < b);
            if ascending || keys.clone().is_sorted_by(|a, b| a > b) {
                for rank in 0..k {
                    let i = if ascending { n - 1 - rank } else { rank };
                    write(rank, i, read(i));
                }
                return;
            }
            // If a sample suggests frequent ties, verify the maximum before
            // partitioning. A tied maximum requires sorting the original row.
            if partition && indexed && keep >= n.div_ceil(8) {
                partition =
                    top1(keys.clone().take(32), true).is_some() || top1(keys, true).is_some();
            }
        }

        // A fixed-size reduction can be vectorized even when storing pairs or indices.
        let skip = |start: usize, cutoff: T| {
            contiguous
                .and_then(|row| row.get(start..start + BLOCK))
                .is_some_and(|block| block.iter().copied().map(key).max().unwrap() <= cutoff)
        };
        let limit = partition.then_some(keep);
        match self {
            Self::Values(buf) => {
                let best = prefix(n, k, limit, read, identity, buf, skip);
                for (rank, &value) in best.iter().enumerate() {
                    write(rank, 0, value);
                }
            }
            Self::Indices(buf) => {
                let best = prefix(n, k, limit, identity, read, buf, skip);
                for (rank, &i) in best.iter().enumerate() {
                    write(rank, i, read(i));
                }
            }
            Self::Pairs(buf) => {
                let best = prefix(n, k, limit, |i| (i, read(i)), |p| p.1, buf, skip);
                for (rank, &(i, value)) in best.iter().enumerate() {
                    write(rank, i, value);
                }
            }
        }
    }
}

fn top1<T: Ord + Copy>(
    mut row: impl Iterator<Item = T> + Clone,
    indexed: bool,
) -> Option<(usize, T)> {
    // A separate reduction lets LLVM vectorize contiguous inputs.
    let max = row.clone().max()?;
    if !indexed {
        return Some((0, max));
    }
    let i = row.position(|x| x == max)?;
    // Only a second maximum can change the coordinate chosen by unstable sort.
    (row.max() != Some(max)).then_some((i, max))
}

#[cfg(feature = "rayon")]
fn par_blocks<T: Send>(
    out: &mut [T],
    count: usize,
) -> impl IndexedParallelIterator<Item = &mut [T]> {
    if out.is_empty() {
        rayon::iter::Either::Left((0..count).into_par_iter().map(|_| &mut [][..]))
    } else {
        let size = out.len() / count;
        rayon::iter::Either::Right(out.par_chunks_exact_mut(size))
    }
}

const BLOCK: usize = 16;

/// Partition the row in batches for small k, or once for larger prefixes.
fn prefix<T: Copy, K: Ord + Copy>(
    n: usize,
    k: usize,
    limit: Option<usize>,
    item: impl Fn(usize) -> T,
    key: impl Fn(T) -> K,
    buf: &mut Vec<T>,
    skip: impl Fn(usize, K) -> bool,
) -> &[T] {
    let order = |&x: &T| Reverse(key(x));
    buf.clear();
    if let Some(keep) = limit {
        let batch = if keep < n.div_ceil(8) { 2 * keep } else { n };
        buf.extend((0..batch).map(&item));
        let trim = |buf: &mut Vec<T>| {
            let cutoff = key(*buf.select_nth_unstable_by_key(keep - 1, order).1);
            buf.truncate(keep);
            cutoff
        };
        // The cutoff can only rise. Even an equal key cannot change the
        // result because indexed selection retains an extra candidate.
        let mut cutoff = trim(buf);
        for start in (batch..n).step_by(BLOCK) {
            if skip(start, cutoff) {
                continue;
            }
            for x in (start..n.min(start + BLOCK)).map(&item) {
                if key(x) <= cutoff {
                    continue;
                }
                buf.push(x);
                if buf.len() == batch {
                    cutoff = trim(buf);
                }
            }
        }
        buf.sort_unstable_by_key(order);
        if keep == k || buf[..keep].windows(2).all(|p| key(p[0]) != key(p[1])) {
            return &buf[..k];
        }
        // Restore the input order to reproduce the unstable sort's tie permutation.
        buf.clear();
    }
    buf.extend((0..n).map(item));
    buf.sort_unstable_by_key(order);
    &buf[..k]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{expand::expand, flip::flip, sort};
    use burn_backend::TensorData;
    use burn_std::Bytes;

    // TensorData equality covers signed zeros, NaN payloads and index dtypes.
    fn check_prefix(input: &FlexTensor, dim: usize, k: usize, dtype: IntDType) {
        let check = |actual: FlexTensor, sorted: FlexTensor| {
            let expected = sorted.narrow(dim, 0, k).into_contiguous();
            assert_eq!(actual.layout(), expected.layout());
            assert_eq!(actual.into_data(), expected.into_data());
        };
        check(
            topk(input.clone(), dim, k),
            sort::sort(input.clone(), dim, true),
        );
        let (values, indices) = topk_with_indices(input.clone(), dim, k, dtype);
        let (sorted, coords) = sort::sort_with_indices(input.clone(), dim, true, dtype);
        check(values, sorted);
        check(indices, coords);
        check(
            argtopk(input.clone(), dim, k, dtype),
            sort::argsort(input.clone(), dim, true, dtype),
        );
    }

    #[test]
    fn float_order_matches_sort_including_half_conversions() {
        let mut data = vec![f32::from_bits(0xffc3_0000); 128];
        data[..9].copy_from_slice(&[
            f32::from_bits(0xffc1_0000),
            -0.0,
            f32::from_bits(0x7fc1_0000),
            f32::INFINITY,
            0.0,
            f32::from_bits(0x7fc2_0000),
            -1.0,
            f32::NEG_INFINITY,
            f32::from_bits(0xffc2_0000),
        ]);
        let data = TensorData::new(data, [128]);
        for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
            let input = FlexTensor::from_data(data.clone().convert_dtype(dtype));
            check_prefix(&input, 0, 1, IntDType::I8);
            check_prefix(&input, 0, 9, IntDType::I8);
        }
    }

    #[test]
    fn signaling_nans_follow_the_half_conversions_used_by_sort() {
        // Pass raw bits so the signaling NaN reaches Flex without an earlier conversion.
        for (dtype, quiet, signaling) in [
            (DType::BF16, 0x7fc0u16, 0x7f81),
            (DType::F16, 0x7e00, 0x7c01),
        ] {
            let mut bits = vec![0u16; 16];
            bits[2] = quiet;
            bits[9] = signaling;
            let input = FlexTensor::new(
                Bytes::from_elems(bits),
                Layout::contiguous(Shape::new([16])),
                dtype,
            );
            check_prefix(&input, 0, 1, IntDType::I8);
            check_prefix(&input, 0, 2, IntDType::I8);
        }
    }

    #[test]
    fn flipped_view_preserves_coordinates_across_selection_threshold() {
        let data = (0..3 * 2 * 130)
            .map(|i| u64::MAX - (i * 37 % 131))
            .collect();
        let input = FlexTensor::from_data(TensorData::new(data, [3, 130, 2]))
            .narrow(0, 1, 2)
            .narrow(1, 1, 128)
            .transpose(0, 2);
        let view = flip(input, &[0, 1]);
        for k in [1, 15, 16, 85, 86] {
            check_prefix(&view, 1, k, IntDType::I8);
        }
    }

    #[test]
    fn ordered_rows_use_logical_coordinates_on_a_broadcast_view() {
        // Adjacent columns run in opposite directions and share a broadcast batch.
        let data = (0..128).flat_map(|i| [3 * i - 13, 411 - 2 * i]).collect();
        let input = FlexTensor::from_data(TensorData::new(data, [1, 128, 2]));
        let view = expand(input, Shape::new([3, 128, 2]));
        check_prefix(&view, 1, 4, IntDType::I8);
        check_prefix(&view, 0, 1, IntDType::I8);
    }

    #[test]
    fn ordered_rows_with_and_without_a_cutoff_tie() {
        let mut data: Vec<_> = (0..128).chain((0..128).rev()).chain(0..128).collect();
        data[256 + 124] = data[256 + 123];
        let input = FlexTensor::from_data(TensorData::new(data, [3, 128]));
        check_prefix(&input, 1, 4, IntDType::I64);
    }

    #[test]
    fn broadcast_axis_preserves_half_nan_conversion_and_signed_zero() {
        let input = FlexTensor::new(
            Bytes::from_elems(vec![0x7c01u16, 0x8000]),
            Layout::contiguous(Shape::new([2, 1])),
            DType::F16,
        );
        let view = expand(input, Shape::new([2, 128]));
        for k in [1, 4, 128] {
            check_prefix(&view, 1, k, IntDType::U8);
        }
    }

    #[test]
    fn skipped_blocks_preserve_late_winners_and_ties() {
        let mut data = vec![-1i32; 123];
        data[..8].copy_from_slice(&[6, 1, 8, 4, 2, 3, 7, 5]);
        data[71] = 9; // Last element of a full block for indexed k = 3.
        data[122] = 7; // The short final block ties the cutoff.
        let input = FlexTensor::from_data(TensorData::new(data, [1, 123]));
        check_prefix(&input, 1, 3, IntDType::U8);
    }

    #[test]
    fn partial_final_batch_preserves_cutoff_ties() {
        // Unique shuffled rows leave a partial batch for k = 7; the second
        // row also has a cutoff tie spanning the initial and final batches.
        let mut data: Vec<_> = (0..131).map(|i| (i * 37) % 131).collect();
        let mut tied = data.clone();
        tied[3] = 125;
        tied[130] = 125;
        data.extend(tied);
        let input = FlexTensor::from_data(TensorData::new(data, [2, 131]));
        for k in [2, 7, 16, 86, 87, 88] {
            check_prefix(&input, 1, k, IntDType::U8);
        }
    }

    #[test]
    fn tied_maximum_and_cutoff_follow_each_unstable_sort() {
        let mut data: Vec<_> = (0..256).map(|i| (i * 37 % 127) as i16).collect();
        // The index-only and paired sorts can choose different maxima here.
        data[1] = 500;
        data[17] = 500;
        data[129] = 500;
        data[152] = 400;
        data[250] = 400;
        let input = FlexTensor::from_data(TensorData::new(data, [2, 128]));
        for k in [1, 2, 3, 32] {
            check_prefix(&input, 1, k, IntDType::U8);
        }
        let vector = input.narrow(0, 0, 1).reshape(Shape::new([128]));
        check_prefix(&vector, 0, 1, IntDType::U8);
    }

    #[test]
    fn empty_results_replace_only_the_selected_dimension() {
        for (mut shape, k) in [
            ([2, 7, 3], 0),
            ([2, 0, 3], 0),
            ([0, 7, 3], 1),
            ([2, 7, 0], 5),
        ] {
            let input = FlexTensor::empty(Shape::new(shape), DType::F64);
            let (values, indices) = topk_with_indices(input.clone(), 1, k, IntDType::U16);
            shape[1] = k;
            let expected = Layout::contiguous(Shape::new(shape));
            assert_eq!(values.layout(), &expected);
            assert_eq!(values.dtype(), DType::F64);
            assert_eq!(indices.layout(), &expected);
            assert_eq!(indices.dtype(), DType::U16);
            assert_eq!(topk(input.clone(), 1, k).layout(), &expected);
            if input.layout().shape()[1] > k {
                assert_eq!(argtopk(input, 1, k, IntDType::U16).layout(), &expected);
            }
        }
    }

    #[test]
    #[should_panic(expected = "topk: input element count overflows usize")]
    fn overflowing_broadcast_cannot_truncate_the_output() {
        let input = FlexTensor::from_data(TensorData::from([[1i32, 4, 2, 3]]));
        // The logical element count wraps to four in release builds.
        let view = expand(input, Shape::new([usize::MAX / 4 + 2, 4]));
        let _ = topk(view, 1, 1);
    }

    #[test]
    fn empty_broadcast_preserves_readable_output_shapes() {
        let rows = usize::MAX / 4 + 2;
        let input = FlexTensor::empty(Shape::new([1, 4, 0]), DType::F32);
        let view = expand(input, Shape::new([rows, 4, 0]));
        let output = topk(view.clone(), 1, 1).into_data();
        assert_eq!(output.shape().as_slice(), &[rows, 1, 0]);

        // A leading zero makes the element count valid even if a stride overflows.
        let leading_zero = view.transpose(0, 2).transpose(1, 2);
        let output = topk(leading_zero, 2, 4).into_data();
        assert_eq!(output.shape().as_slice(), &[0, rows, 4]);
    }

    #[test]
    #[should_panic(expected = "topk: output element count overflows usize")]
    fn empty_broadcast_rejects_an_unreadable_output_prefix() {
        let input = FlexTensor::empty(Shape::new([1, 4, 0]), DType::F32);
        let view = expand(input, Shape::new([usize::MAX / 4 + 2, 4, 0]));
        let _ = topk(view, 1, 4);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn independent_rows_at_parallel_threshold() {
        let n = 512;
        let rows = crate::ops::PARALLEL_THRESHOLD / n;
        let data = (0..rows * n)
            .map(|i| (i / n * n + (i + i / n) % n) as i32)
            .collect();
        let input = FlexTensor::from_data(TensorData::new(data, [rows, n]));
        let strided = input.transpose(0, 1).to_contiguous().transpose(0, 1);
        let middle = input.reshape(Shape::new([rows / 2, n, 2]));
        for view in [input.narrow(0, 0, rows - 1), input, strided, middle] {
            check_prefix(&view, 1, 4, IntDType::U16);
        }
    }
}

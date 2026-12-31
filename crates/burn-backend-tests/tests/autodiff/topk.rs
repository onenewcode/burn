use super::*;
use burn_tensor::{TensorData, Tolerance};

#[test]
fn should_diff_topk() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<1>::from_data([3.0, 8.0, 2.0, 5.0], &device).require_grad();
    let weights = TestTensor::<1>::from_data([2.0, 3.0], &device);

    let values = tensor.clone().topk(2, 0);
    values
        .clone()
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([8.0, 5.0]), Tolerance::default());

    let grads = values.mul(weights).backward();
    let grad = tensor.grad(&grads).unwrap();

    grad.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([0.0, 2.0, 0.0, 3.0]),
        Tolerance::default(),
    );
}

#[test]
fn should_diff_topk_with_indices_at_the_returned_coordinates() {
    let device = AutodiffDevice::new();
    let mut data = [0.0; 128];
    data[1] = 8.0;
    data[17] = 8.0;
    data[89] = 8.0;
    let tensor = TestTensor::<1>::from_data(data, &device).require_grad();
    let weights = TestTensor::<1>::from_data([2.0, 3.0], &device);

    let (values, indices) = tensor.clone().topk_with_indices(2, 0);
    let grads = values.mul(weights).backward();

    // The backend chooses which tied positions receive the two distinct weights.
    let mut expected = [0.0; 128];
    for (index, weight) in indices.into_data().iter::<i32>().zip([2.0, 3.0]) {
        expected[index as usize] = weight;
    }
    tensor
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from(expected), Tolerance::default());
}

#[test]
fn should_diff_empty_topk_with_indices() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<1>::from_data([3.0, 8.0, 2.0, 5.0], &device).require_grad();
    let (values, indices) = tensor.clone().topk_with_indices(0, 0);
    assert_eq!(values.dims(), [0]);
    assert_eq!(indices.dims(), [0]);

    let grads = values.backward();
    tensor
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([0.0; 4]), Tolerance::default());
}

#[test]
fn should_diff_topk_at_a_tied_cutoff() {
    let device = AutodiffDevice::new();
    let mut data = [0.0; 16];
    data[2] = 4.0;
    data[7] = 5.0;
    data[13] = 4.0;
    let tensor = TestTensor::<1>::from_data(data, &device).require_grad();
    let weights = TestTensor::<1>::from_data([2.0, 3.0], &device);
    let (_, indices) = tensor.clone().without_autodiff().topk_with_indices(2, 0);
    let grads = tensor.clone().topk(2, 0).mul(weights).backward();

    let mut expected = [0.0; 16];
    expected[7] = 2.0;
    expected[indices.into_data().iter::<i32>().nth(1).unwrap() as usize] = 3.0;
    tensor
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from(expected), Tolerance::default());
}

#[test]
fn should_diff_topk_along_non_final_dim() {
    let device = AutodiffDevice::new();
    let tensor =
        TestTensor::<3>::from_data([[[1.0, 6.0], [5.0, 2.0], [3.0, 4.0]]], &device).require_grad();
    let weights = TestTensor::<3>::from_data([[[2.0, 3.0], [4.0, 5.0]]], &device);

    let values = tensor.clone().topk(2, 1);
    values.clone().into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([[[5.0, 6.0], [3.0, 4.0]]]),
        Tolerance::default(),
    );

    let grads = values.mul(weights).backward();
    let grad = tensor.grad(&grads).unwrap();

    grad.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([[[0.0, 3.0], [2.0, 0.0], [4.0, 5.0]]]),
        Tolerance::default(),
    );
}

#[test]
fn should_diff_topk_when_k_equals_dimension_size() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<2>::from_data([[1.0, 4.0], [3.0, 2.0]], &device).require_grad();
    let weights = TestTensor::<2>::from_data([[2.0, 3.0], [4.0, 5.0]], &device);

    let values = tensor.clone().topk(2, 0);
    let grads = values.mul(weights).backward();
    let grad = tensor.grad(&grads).unwrap();

    grad.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([[4.0, 3.0], [2.0, 5.0]]),
        Tolerance::default(),
    );
}

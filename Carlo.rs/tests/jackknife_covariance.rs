use carlo_rs::jackknife;
use ndarray::array;

#[test]
fn correlated_deletions_preserve_components() {
    let data = array![[1., 2., 3.], [4., 2., 0.]].into_dyn();
    let (mean, error, cov) = jackknife(|xs| xs[0].clone(), &[data], true).unwrap();
    let cov = cov.unwrap();
    assert_eq!(mean, array![2., 2.].into_dyn());
    assert_eq!(cov.shape(), &[2, 2]);
    assert!((cov[[0, 1]] + 2. / 3.).abs() < 1e-14);
    assert_eq!(cov[[0, 1]], cov[[1, 0]]);
    for i in 0..2 {
        assert!((cov[[i, i]] - error[i].powi(2)).abs() < 1e-14);
    }
}

#[test]
fn misaligned_deletions_are_rejected() {
    let data = [array![1., 2., 3.].into_dyn(), array![1., 2.].into_dyn()];
    assert!(jackknife(|xs| xs[0].clone(), &data, false).is_err());
}

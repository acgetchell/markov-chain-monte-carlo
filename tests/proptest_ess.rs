//! Metamorphic ESS/MCSE contracts, independent of autocovariance implementation.

use markov_chain_monte_carlo::{
    EssEstimate, EssEstimator, MeanMcse, MonteCarloError, QuantileMcse,
};
use proptest::prelude::*;

fn varying_chains() -> impl Strategy<Value = Vec<Vec<f64>>> {
    (2usize..=4, 2usize..=16)
        .prop_flat_map(|(chains, half)| {
            prop::collection::vec(prop::collection::vec(-16i16..=16, half), 2 * chains)
        })
        .prop_map(|mut halves| {
            // Admit data by construction, rather than filtering on an estimator.
            for half in &mut halves {
                half[1] = half[0] + 1;
            }
            halves
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[a, b]| a.iter().chain(b).map(|&x| f64::from(x)).collect())
                .collect()
        })
}

// Integer draws and twentieths allow an exact type-7 indicator oracle:
// compare 20*x directly to a weighted sum of adjacent order statistics.
fn indicator_error(
    chains: &[Vec<f64>],
    sorted: &[f64],
    twentieths: usize,
) -> Option<MonteCarloError> {
    let rank = (sorted.len() - 1) * twentieths;
    let lower = rank / 20;
    let weight = f64::from(u8::try_from(rank % 20).unwrap());
    let cutoff = (20.0 - weight).mul_add(sorted[lower], weight * sorted[lower + 1]);
    let included = |x: f64| x * 20.0 <= cutoff;
    if included(*sorted.last().unwrap()) {
        return Some(MonteCarloError::DegenerateIndicator);
    }
    chains
        .iter()
        .all(|chain| {
            chain
                .chunks_exact(chain.len() / 2)
                .all(|half| half.iter().all(|&x| included(x) == included(half[0])))
        })
        .then_some(MonteCarloError::NoWithinChainVariation)
}

fn check_balanced_median(chain: &[f64]) {
    let scaled: Vec<_> = chain.iter().map(|&x| 16.0_f64.mul_add(x, 512.0)).collect();
    for (draws, interval) in [(chain, [0.0, 1.0]), (&scaled[..], [512.0, 528.0])] {
        let chains = [draws, draws];
        let ess = EssEstimate::estimate(&chains, EssEstimator::Quantile(0.5)).unwrap();
        assert!(ess.value() > 0.0);
        let result = QuantileMcse::estimate(&chains, 0.5).unwrap();
        assert_eq!(result.interval(), interval);
    }
}

#[test]
fn shortest_balanced_median_is_available_in_both_units() {
    check_balanced_median(&[0.0, 1.0, 0.0, 1.0]);
}

proptest! {
    #[test]
    fn distinct_tail_intervals_survive_exact_unit_changes(shift in -512i16..512, exponent in -8i32..=8) {
        // Four length-two halves give ESS = 8 log10(8). For the lower tail
        // the beta CDF at 1/8, 2/8, 3/8 is 0.511, 0.830, 0.955. The upper
        // tail reverses the probabilities before floor/ceil rank selection.
        let scale = 2.0_f64.powi(exponent);
        let transform = |value: f64| scale.mul_add(value, f64::from(shift));
        let a = [0.0, 1.0, 2.0, 3.0].map(transform);
        let b = [4.0, 5.0, 6.0, 7.0].map(transform);
        for (p, bounds) in [(0.05, [0.0, 2.0]), (0.95, [4.0, 7.0])] {
            let mcse = QuantileMcse::estimate(&[&a, &b], p).unwrap();
            prop_assert_eq!(mcse.interval().map(f64::to_bits), bounds.map(transform).map(f64::to_bits));
            prop_assert_eq!(mcse.value().to_bits(), (scale * (bounds[1] - bounds[0]) * 0.5).to_bits());
        }
    }

    #[test]
    fn balanced_binary_median_keeps_its_interval(pairs in prop::collection::vec(any::<bool>(), 2..17)) {
        let draws: Vec<_> = pairs.into_iter().flat_map(|first| [f64::from(first), f64::from(!first)]).collect();
        check_balanced_median(&draws);
    }

    #[test]
    fn affine_units_preserve_information(chains in varying_chains()) {
        let borrowed: Vec<_> = chains.iter().map(Vec::as_slice).collect();
        let mut sorted: Vec<_> = chains.iter().flatten().copied().collect();
        sorted.sort_unstable_by(f64::total_cmp);
        let middle = sorted.len() / 2;
        let distinct_middle = sorted[middle - 1] < sorted[middle];
        // This unit change is exact for the small integer inputs and preserves
        // reduction order. Reordering can round a zero autocorrelation pair to
        // either side of the stopping boundary; tests/ess.rs checks reordering
        // against the reference corpus and retains that boundary counterexample.
        let transformed: Vec<Vec<_>> = chains.iter().map(|chain| {
            chain.iter().map(|&x| 16.0_f64.mul_add(x, 512.0)).collect()
        }).collect();
        let transformed: Vec<_> = transformed.iter().map(Vec::as_slice).collect();
        for method in [EssEstimator::Mean, EssEstimator::Bulk, EssEstimator::Quantile(0.5)] {
            let original = EssEstimate::estimate(&borrowed, method);
            let changed = EssEstimate::estimate(&transformed, method);
            let expected = if matches!(method, EssEstimator::Quantile(_)) { indicator_error(&chains, &sorted, 10) } else { None };
            prop_assert_eq!(original.as_ref().err(), expected.as_ref());
            match (original, changed) {
                (Ok(a), Ok(b)) => prop_assert!((a.value() / b.value() - 1.0).abs() < 2e-10,
                    "{method:?}: original={}, transformed={}", a.value(), b.value()),
                (Err(a), Err(b)) => {
                    prop_assert!(matches!(method, EssEstimator::Quantile(_)),
                        "varying halves must support {method:?}: {a:?}, {b:?}");
                    prop_assert!(matches!(a,
                        MonteCarloError::DegenerateIndicator | MonteCarloError::NoWithinChainVariation),
                        "unexpected quantile ESS error: {a:?}");
                    prop_assert_eq!(a, b);
                }
                (a, b) => prop_assert!(false, "availability changed: {:?}, {:?}", a, b),
            }
        }
        let a = MeanMcse::estimate(&borrowed).unwrap();
        let b = MeanMcse::estimate(&transformed).unwrap();
        prop_assert!((b.value() / (16.0 * a.value()) - 1.0).abs() < 2e-10);
        for (p, twentieths) in [(0.05, 1), (0.5, 10), (0.95, 19)] {
            let expected = indicator_error(&chains, &sorted, twentieths);
            let ess = EssEstimate::estimate(&borrowed, EssEstimator::Quantile(p));
            prop_assert_eq!(ess.as_ref().err(), expected.as_ref());
            match (QuantileMcse::estimate(&borrowed, p), QuantileMcse::estimate(&transformed, p)) {
                (Ok(a), Ok(b)) => {
                    prop_assert!(expected.is_none());
                    prop_assert!((b.quantile() - 16.0_f64.mul_add(a.quantile(), 512.0)).abs() < 2e-12);
                    // Bounds are selected integer observations; their affine
                    // units and half-differences must be exactly representable.
                    prop_assert_eq!(b.value().to_bits(), (16.0 * a.value()).to_bits());
                    prop_assert_eq!(b.interval().map(f64::to_bits),
                        a.interval().map(|x| 16.0_f64.mul_add(x, 512.0).to_bits()));
                }
                (Err(a), Err(b)) => {
                    // The median's symmetric beta bounds straddle 1/2. For this
                    // even pool they must span both central order statistics.
                    prop_assert!(expected.is_some() || twentieths != 10 || !distinct_middle,
                        "valid median indicator with distinct middle draws must have positive interval width: {:?}", a);
                    prop_assert_eq!(a, expected.unwrap_or(MonteCarloError::CollapsedQuantileInterval));
                    prop_assert_eq!(a, b);
                }
                (a, b) => prop_assert!(false, "MCSE availability changed at {}: {:?}, {:?}", p, a, b),
            }
        }
    }

    #[test]
    fn bulk_ess_preserves_ties_under_nonlinear_monotone_transforms(chains in varying_chains()) {
        let borrowed: Vec<_> = chains.iter().map(Vec::as_slice).collect();
        let cubic: Vec<Vec<_>> = chains.iter().map(|chain| {
            chain.iter().map(|x| x.powi(3)).collect()
        }).collect();
        let cubic: Vec<_> = cubic.iter().map(Vec::as_slice).collect();
        let original = EssEstimate::estimate(&borrowed, EssEstimator::Bulk).unwrap();
        let changed = EssEstimate::estimate(&cubic, EssEstimator::Bulk).unwrap();
        prop_assert_eq!(original, changed);
    }
}

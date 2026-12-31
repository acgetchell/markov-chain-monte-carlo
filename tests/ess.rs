//! Public multi-chain ESS/MCSE contracts and independent `ArviZ` 0.22.0 fixtures.

use std::{error::Error, time::Duration};

use approx::assert_relative_eq;
use markov_chain_monte_carlo::{
    CombinedRhat, DiagnosticTiming, DiagnosticTimingError, EssEstimate, EssEstimator, MeanMcse,
    MonteCarloError, MultiChainDiagnostics, PooledRanks, QuantileDiagnostics, QuantileMcse,
    SplitRhat, SplitRhatError, TailEss,
};
use serde_json::Value;

fn error_name(error: MonteCarloError) -> &'static str {
    match error {
        MonteCarloError::ConstantSamples => "ConstantSamples",
        MonteCarloError::NoWithinChainVariation => "NoWithinChainVariation",
        MonteCarloError::DegenerateIndicator => "DegenerateIndicator",
        MonteCarloError::CollapsedQuantileInterval => "CollapsedQuantileInterval",
        _ => panic!("unexpected fixture error: {error:?}"),
    }
}

/// Exported diagnostics retain a useful reason as well as the typed failure.
fn assert_precision_error(error: MonteCarloError, expected: MonteCarloError, message: &str) {
    assert_eq!(error, expected);
    assert_eq!(error.to_string(), message);
    assert!(error.source().is_none());
}

fn assert_timing_error(
    error: DiagnosticTimingError,
    expected: DiagnosticTimingError,
    message: &str,
) {
    assert_eq!(error, expected);
    assert_eq!(error.to_string(), message);
    assert!(error.source().is_none());
}

fn check_reference(case: &Value, metric: &str, actual: Result<f64, MonteCarloError>) {
    let name = case["name"].as_str().unwrap();
    if let Some(expected) = case["unavailable"][metric].as_str() {
        assert_eq!(
            error_name(actual.unwrap_err()),
            expected,
            "{name}: {metric}"
        );
    } else {
        let actual = actual.unwrap_or_else(|error| panic!("{name}: {metric}: {error:?}"));
        let expected = case["reference"][metric].as_f64().unwrap();
        assert!(actual.is_finite());
        assert!(
            (actual - expected).abs() <= 2e-11_f64.mul_add(expected.abs(), 2e-13),
            "{name} {metric}: actual={actual:.17e}, expected={expected:.17e}"
        );
    }
}

#[test]
fn pinned_reference_corpus_and_input_immutability() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/ess.json")).unwrap();
    assert_eq!(fixture["reference"]["version"], "0.22.0");
    assert_eq!(fixture["reference"]["relative_tolerance"], 2e-11);
    assert_eq!(fixture["reference"]["absolute_tolerance"], 2e-13);
    let cases = fixture["cases"].as_array().unwrap();
    let names: Vec<_> = cases
        .iter()
        .map(|case| case["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "independent",
            "positive_correlation",
            "antithetic",
            "location_disagreement",
            "scale_disagreement",
            "heavy_tails",
            "counts",
            "binary",
            "odd_lengths",
            "constant",
            "stuck_halves",
            "minimum_length",
            "one_constant_half"
        ]
    );
    for case in cases {
        let chains: Vec<Vec<f64>> = serde_json::from_value(case["chains"].clone()).unwrap();
        let before: Vec<_> = chains.iter().flatten().map(|x| x.to_bits()).collect();
        let borrowed: Vec<_> = chains.iter().map(Vec::as_slice).collect();
        check_shared(&borrowed, &[0.05, 0.5, 0.95]);
        for (metric, estimator) in [
            ("mean_ess", EssEstimator::Mean),
            ("bulk_ess", EssEstimator::Bulk),
            ("q05_ess", EssEstimator::Quantile(0.05)),
            ("q50_ess", EssEstimator::Quantile(0.5)),
            ("q95_ess", EssEstimator::Quantile(0.95)),
        ] {
            let result = EssEstimate::estimate(&borrowed, estimator);
            check_reference(case, metric, result.map(EssEstimate::value));
            if let Ok(ess) = result {
                assert_eq!(ess.estimator(), estimator);
                assert_eq!(ess.chain_count(), chains.len());
                assert_eq!(ess.samples_per_chain(), chains[0].len());
                assert_eq!(ess.samples_per_split_chain(), chains[0].len() / 2);
                assert_eq!(ess.sample_count(), chains.len() * 2 * (chains[0].len() / 2));
                assert_eq!(ess.original_sample_count(), chains.len() * chains[0].len());
                assert!(ess.relative() > 0.0);
                let count = f64::from(u32::try_from(ess.sample_count()).unwrap());
                assert!(ess.relative() <= count.log10() + 1e-12);
            }
        }
        check_reference(
            case,
            "mean_mcse",
            MeanMcse::estimate(&borrowed).map(MeanMcse::value),
        );
        for (label, p) in [("q05", 0.05), ("q50", 0.5), ("q95", 0.95)] {
            let result = QuantileMcse::estimate(&borrowed, p);
            check_reference(
                case,
                &format!("{label}_mcse"),
                result.map(QuantileMcse::value),
            );
            if let Ok(mcse) = result {
                check_reference(case, &format!("{label}_value"), Ok(mcse.quantile()));
                assert_eq!(
                    mcse.effective_sample_size().estimator(),
                    EssEstimator::Quantile(p)
                );
                assert!(mcse.interval()[0] < mcse.interval()[1]);
            }
        }
        let tail = TailEss::estimate(&borrowed).unwrap();
        check_reference(case, "q05_ess", tail.lower().map(EssEstimate::value));
        check_reference(case, "q95_ess", tail.upper().map(EssEstimate::value));
        assert_eq!(
            tail.sample_count(),
            chains.len() * 2 * (chains[0].len() / 2)
        );
        if tail.lower().is_err() || tail.upper().is_err() {
            assert!(tail.minimum().is_none());
            assert_eq!(tail.value(), None);
            assert_eq!(tail.relative(), None);
        } else {
            check_reference(case, "tail_ess", Ok(tail.value().unwrap()));
            assert_eq!(tail.relative(), Some(tail.minimum().unwrap().relative()));
        }
        assert_eq!(
            before,
            chains
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn quantile_indicator_excludes_the_upper_endpoint_after_span_rounding() {
    let high = 2.0_f64.powi(54);
    let draws = [1.0, high, high, high, high, high];
    let other = [high; 6];
    let p = 1.0_f64.next_down() / 11.0;
    // The interpolated cutoff rounds to high - 2. Only the first draw qualifies.
    let estimate = EssEstimate::estimate(&[&draws, &other], EssEstimator::Quantile(p)).unwrap();
    let indicator = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let direct = EssEstimate::estimate(&[&indicator, &[0.0; 6]], EssEstimator::Mean).unwrap();
    assert_eq!(estimate.value(), direct.value());
}

#[test]
fn quantile_interpolation_preserves_subnormal_order_statistics() {
    let unit = f64::from_bits(1);
    // Both pairs have exact midpoint unit, including across the normal/subnormal boundary.
    for base in [0, f64::MIN_POSITIVE.to_bits()] {
        let lower = -f64::from_bits(base + 1);
        let upper = f64::from_bits(base + 3);
        let chain = [lower, upper, lower, upper];
        let estimate = QuantileMcse::estimate(&[&chain, &chain], 0.5).unwrap();
        assert_eq!(estimate.quantile().to_bits(), unit.to_bits());
        assert_eq!(estimate.interval(), [lower, upper]);
        assert_eq!(estimate.value().to_bits(), base + 2);
    }

    // Position 3.25 in the eight sorted draws gives -3u + (6u)/4, which rounds to -2u.
    let chain = [-3.0 * unit, 3.0 * unit, -3.0 * unit, 3.0 * unit];
    let estimate = QuantileMcse::estimate(&[&chain, &chain], 3.25 / 7.0).unwrap();
    assert_eq!(estimate.quantile().to_bits(), (-2.0 * unit).to_bits());

    // For these endpoints (3a + b)/4 = 3u/4, where u is one subnormal unit.
    // Reflecting the endpoints and probability reverses the sign.
    let normal_boundary = f64::MIN_POSITIVE.to_bits();
    let a = -f64::from_bits(normal_boundary - 3);
    let b = 3.0 * f64::from_bits(normal_boundary - 2);
    for (lower, upper, position, expected) in [(a, b, 3.25, unit), (-b, -a, 3.75, -unit)] {
        let chain = [lower, upper, lower, upper];
        let estimate = QuantileMcse::estimate(&[&chain, &chain], position / 7.0).unwrap();
        assert_eq!(estimate.quantile().to_bits(), expected.to_bits());
    }
}

#[test]
fn quantile_rounds_once_across_the_subnormal_boundary() {
    let unit = f64::from_bits(1);
    let boundary = 1_u64 << 52;
    let eighth_span = 1_u64 << 50;
    // Expected cutoffs come from exact interpolation in units of the least subnormal.
    let cases = [
        // 5/2 + 2^-54 with an exactly representable span.
        (eighth_span - 2, 7 * eighth_span + 4, 0.125_f64.next_up(), 3),
        // At span 2^53 + 1, positions 1/2 ± 2^-53 give ±(5/2 + 2^-53).
        (boundary - 1, boundary + 2, 0.5_f64.next_up(), 3),
        (
            boundary + 2,
            boundary - 1,
            1.0 - 0.5_f64.next_up(),
            (-3.0 * unit).to_bits(),
        ),
        // -(2^52 - 2) + (2^54 + 2)/4 = 5/2, which ties to even.
        (boundary - 2, 2 * boundary + boundary / 2 + 2, 0.25, 2),
        // From -u to 1/2 at position 7u, the cutoff is (5/2 + 7u)u.
        (1, 0.5_f64.to_bits(), 7.0 * unit, 3),
        // The normal cutoff (37/32) * 2^52 + 15/8 rounds up by 1/8 unit.
        (
            boundary / 4 - 5,
            2 * boundary,
            0.625,
            37 * boundary / 32 + 2,
        ),
    ];
    for (lower_bits, upper_bits, position, expected_bits) in cases {
        let lower = -f64::from_bits(lower_bits);
        let upper = f64::from_bits(upper_bits);
        let first = [lower, upper, upper, upper];
        let second = [upper; 4];
        check_shared(&[&first, &second], &[position / 7.0]);
        let estimate = QuantileMcse::estimate(&[&first, &second], position / 7.0).unwrap();
        assert_eq!(estimate.quantile().to_bits(), expected_bits);
    }
}

#[test]
fn chain_order_and_time_reversal_match_reference_corpus() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/ess.json")).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let chains: Vec<Vec<f64>> = serde_json::from_value(case["chains"].clone()).unwrap();
        for (reverse_chains, reverse_time) in [(true, false), (false, true), (true, true)] {
            let mut reordered = chains.clone();
            if reverse_chains {
                reordered.reverse();
            }
            if reverse_time {
                for chain in reordered.iter_mut().step_by(2) {
                    chain.reverse();
                }
            }
            let borrowed: Vec<_> = reordered.iter().map(Vec::as_slice).collect();
            for (metric, estimator) in [
                ("mean_ess", EssEstimator::Mean),
                ("bulk_ess", EssEstimator::Bulk),
                ("q05_ess", EssEstimator::Quantile(0.05)),
                ("q50_ess", EssEstimator::Quantile(0.5)),
                ("q95_ess", EssEstimator::Quantile(0.95)),
            ] {
                check_reference(
                    case,
                    metric,
                    EssEstimate::estimate(&borrowed, estimator).map(EssEstimate::value),
                );
            }
            check_reference(
                case,
                "mean_mcse",
                MeanMcse::estimate(&borrowed).map(MeanMcse::value),
            );
            for (label, probability) in [("q05", 0.05), ("q50", 0.5), ("q95", 0.95)] {
                let mcse = QuantileMcse::estimate(&borrowed, probability);
                check_reference(
                    case,
                    &format!("{label}_mcse"),
                    mcse.map(QuantileMcse::value),
                );
                if let Ok(mcse) = mcse {
                    check_reference(case, &format!("{label}_value"), Ok(mcse.quantile()));
                }
            }
        }
    }
}

#[test]
fn mean_ess_keeps_the_positive_even_lag_across_batch_boundaries() {
    // Four identical ramps of length n have no between-half variance.
    // Summing the centered integer products gives, for k > 0,
    // rho[k] = 1 - k*(3*n² - 1 - 2*k²)/(n*(n² - 1)) - 1/(n - 1).
    // The first negative pair starts at lag 12 or 24 respectively. Each
    // has a positive even term, included once in the exact times below.
    for (n, time) in [(35, 13639.0 / 1190.0), (68, 1537.0 / 67.0)] {
        let chain = (0..n).map(f64::from).collect::<Vec<_>>().repeat(2);
        let ess = EssEstimate::estimate(&[&chain, &chain], EssEstimator::Mean).unwrap();
        assert!(!ess.is_regularized());
        assert_relative_eq!(ess.value(), f64::from(4 * n) / time, epsilon = 1e-12);
    }
}

#[test]
fn last_nonnegative_pair_can_contribute_a_negative_even_term() {
    // Four length-five halves give W=4/5 and V+=73/75. Direct biased
    // autocovariances yield (rho1, rho2, rho3) = (-7, -19, 89)/365.
    // The second pair is strictly positive. At the lag boundary only
    // rho2 contributes, so tau = 1 + 2*rho1 + rho2 = 332/365.
    let a = [0.0, 0.0, 2.0, 0.0, 0.0].repeat(2);
    let b = [1.0, 1.0, 3.0, 1.0, 1.0].repeat(2);
    let ess = EssEstimate::estimate(&[&a, &b], EssEstimator::Mean).unwrap();
    assert!(!ess.is_regularized());
    assert_relative_eq!(ess.value(), 20.0 * 365.0 / 332.0, epsilon = 1e-12);
}

#[test]
fn median_indicator_zero_pair_has_only_the_two_reference_rounding_limits() {
    // CI counterexample: the exact median is -1. With eight five-draw halves,
    // indicator W=9/40 and V+=13/50 give rho[1]=1/10, rho[2]=-3/260,
    // rho[3]=3/260. Their second pair is exactly zero. Floating reductions may
    // retain or discard it under ArviZ's >= 0 rule; at this finite-lag boundary
    // tau is respectively 309/260 or 6/5. Tight reordering invariance is false,
    // but each result must agree with one of these independently derived limits.
    let chains = [
        [0., 1., -2., -2., 0., -3., -2., -2., 0., -2.],
        [-3., -2., 0., 0., 0., 0., 1., 0., -2., -2.],
        [0., 1., 0., 0., 0., -2., -1., 0., -1., -1.],
        [0., 1., -1., 0., -1., -2., -1., -1., 0., -1.],
    ];
    let borrowed: Vec<_> = chains.iter().map(<[f64; 10]>::as_slice).collect();
    let reordered: Vec<Vec<_>> = chains
        .iter()
        .rev()
        .enumerate()
        .map(|(index, chain)| {
            let mut values = chain.to_vec();
            if index % 2 == 0 {
                values.reverse();
            }
            values
        })
        .collect();
    let reordered: Vec<_> = reordered.iter().map(Vec::as_slice).collect();
    for draws in [&borrowed, &reordered] {
        let ess = EssEstimate::estimate(draws, EssEstimator::Quantile(0.5)).unwrap();
        assert!(!ess.is_regularized());
        assert!(
            [10400.0 / 309.0, 100.0 / 3.0]
                .into_iter()
                .any(|limit| (ess.value() - limit).abs() < 2e-12),
            "unexpected zero-pair ESS: {}",
            ess.value()
        );
    }
}

#[test]
fn between_chain_disagreement_and_antithetic_regularization_are_visible() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/ess.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    let independent = cases[0]["reference"]["mean_ess"].as_f64().unwrap();
    let separated: Vec<Vec<f64>> = serde_json::from_value(cases[3]["chains"].clone()).unwrap();
    let borrowed: Vec<_> = separated.iter().map(Vec::as_slice).collect();
    let mean = EssEstimate::estimate(&borrowed, EssEstimator::Mean).unwrap();
    assert!(mean.value() < independent / 10.0);
    // Exact alternating halves give a negative estimated time; the declared
    // reference bound sets ESS=S*log10(S), with a visible regularization flag.
    let alternating: Vec<_> = (0..32).map(|i| f64::from(i % 2)).collect();
    let ess = EssEstimate::estimate(&[&alternating, &alternating], EssEstimator::Mean).unwrap();
    assert!(ess.is_regularized());
    assert_relative_eq!(ess.value(), 64.0 * 64.0_f64.log10(), epsilon = 1e-12);
    assert!(ess.relative() > 1.0);
}

#[test]
fn precision_estimators_share_method_neutral_chain_count_errors() {
    let valid = [0.0, 1.0, 2.0, 3.0];
    for result in [
        EssEstimate::estimate(&[&valid], EssEstimator::Mean).map(drop),
        MeanMcse::estimate(&[&valid]).map(drop),
        QuantileMcse::estimate(&[&valid], 0.5).map(drop),
        TailEss::estimate(&[&valid]).map(drop),
    ] {
        let error = result.unwrap_err();
        assert!(matches!(
            error,
            MonteCarloError::Input(SplitRhatError::InsufficientChains { count: 1, .. })
        ));
        let cause = error.source().unwrap();
        assert!(matches!(
            cause.downcast_ref::<SplitRhatError>(),
            Some(SplitRhatError::InsufficientChains { count: 1, .. })
        ));
        assert_eq!(error.to_string(), cause.to_string());
        assert_eq!(
            error.to_string(),
            "at least two original chains are required, got 1"
        );
        assert!(cause.source().is_none());
    }
}

#[test]
fn inputs_probabilities_and_degenerate_results_have_typed_outcomes() {
    let valid = [0.0, 1.0, 2.0, 3.0];
    for probability in [
        0.0,
        -0.0,
        1.0,
        -0.1,
        1.1,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        // Probability errors precede malformed chains, including empty input.
        assert_precision_error(
            EssEstimate::estimate(&[], EssEstimator::Quantile(probability)).unwrap_err(),
            MonteCarloError::InvalidProbability,
            "quantile probability must be finite and in (0, 1)",
        );
        assert_precision_error(
            QuantileMcse::estimate(&[], probability).unwrap_err(),
            MonteCarloError::InvalidProbability,
            "quantile probability must be finite and in (0, 1)",
        );
    }
    assert!(matches!(
        EssEstimate::estimate(&[&valid, &[0.0; 3]], EssEstimator::Bulk),
        Err(MonteCarloError::Input(
            SplitRhatError::InsufficientSamples {
                chain_index: 1,
                count: 3,
                ..
            }
        ))
    ));
    assert!(matches!(
        MeanMcse::estimate(&[&valid, &[0.0; 5]]),
        Err(MonteCarloError::Input(SplitRhatError::UnequalLengths {
            chain_index: 1,
            expected: 4,
            actual: 5,
            ..
        }))
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let omitted = [0.0, 1.0, bad, 2.0, 3.0];
        assert!(matches!(
            TailEss::estimate(&[&omitted, &omitted]),
            Err(MonteCarloError::Input(SplitRhatError::NonFiniteSample {
                chain_index: 0,
                sample_index: 2,
                ..
            }))
        ));
    }
    let zeros = [-0.0, 0.0, -0.0, 0.0];
    let unavailable = EssEstimate::estimate(&[&zeros, &zeros], EssEstimator::Mean).unwrap_err();
    assert_precision_error(
        unavailable,
        MonteCarloError::ConstantSamples,
        "ESS is unavailable for constant retained samples",
    );
    let stuck = [0.0, 0.0, 1.0, 1.0];
    assert_precision_error(
        EssEstimate::estimate(&[&stuck, &stuck], EssEstimator::Mean).unwrap_err(),
        MonteCarloError::NoWithinChainVariation,
        "ESS is unavailable without variation in any split half",
    );
    let binary = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    assert_precision_error(
        QuantileMcse::estimate(&[&binary, &binary], 0.05).unwrap_err(),
        MonteCarloError::CollapsedQuantileInterval,
        "quantile MCSE interval collapsed; uncertainty is unavailable",
    );
    let tail = TailEss::estimate(&[&binary, &binary]).unwrap();
    assert!(tail.lower().is_ok());
    assert_precision_error(
        tail.upper().unwrap_err(),
        MonteCarloError::DegenerateIndicator,
        "quantile ESS is unavailable for constant retained indicators",
    );
    assert_eq!(tail.value(), None);
}

#[test]
fn timing_requires_present_positive_matching_workload() {
    let values = [0., 1., 3., 2., 1., 0., 2., 3.];
    let ess = EssEstimate::estimate(&[&values, &values], EssEstimator::Bulk).unwrap();
    assert_timing_error(
        ess.per_second(None).unwrap_err(),
        DiagnosticTimingError::MissingTiming,
        "ESS rate requires timing of the analyzed workload",
    );
    assert_timing_error(
        DiagnosticTiming::try_new(Duration::ZERO, 2, 8).unwrap_err(),
        DiagnosticTimingError::ZeroDuration,
        "ESS rate requires a nonzero duration",
    );
    assert_timing_error(
        DiagnosticTiming::try_new(Duration::from_secs(1), 0, 8).unwrap_err(),
        DiagnosticTimingError::InvalidCounts,
        "timed chain and draw counts must be positive",
    );
    assert_timing_error(
        DiagnosticTiming::try_new(Duration::from_secs(1), 2, 0).unwrap_err(),
        DiagnosticTimingError::InvalidCounts,
        "timed chain and draw counts must be positive",
    );
    let full_run = DiagnosticTiming::try_new(Duration::from_secs(2), 2, 16).unwrap();
    assert!(matches!(
        ess.per_second(Some(&full_run)),
        Err(DiagnosticTimingError::CountMismatch {
            expected_chains: 2,
            expected_samples_per_chain: 8,
            actual_chains: 2,
            actual_samples_per_chain: 16,
            ..
        })
    ));
    let timing = DiagnosticTiming::try_new(Duration::from_secs(2), 2, 8).unwrap();
    assert_eq!(timing.elapsed(), Duration::from_secs(2));
    assert_eq!(timing.chain_count(), 2);
    assert_eq!(timing.samples_per_chain(), 8);
    assert_relative_eq!(
        ess.per_second(Some(&timing)).unwrap(),
        ess.value() / 2.0,
        epsilon = 1e-14
    );
    let unavailable = TailEss::estimate(&[&[1.0; 8], &[1.0; 8]]).unwrap();
    assert_eq!(
        unavailable.per_second(None),
        Err(DiagnosticTimingError::MissingTiming)
    );
    assert!(matches!(
        unavailable.per_second(Some(&full_run)),
        Err(DiagnosticTimingError::CountMismatch { .. })
    ));
    assert_eq!(unavailable.per_second(Some(&timing)), Ok(None));
}

#[test]
fn odd_length_ess_rates_require_timing_of_all_original_draws() {
    let a = [0., 4., 2., 6., 3.5, 1., 5., 3., 7.];
    let b = [8., 12., 10., 14., 11.5, 9., 13., 11., 15.];
    let ess = EssEstimate::estimate(&[&a, &b], EssEstimator::Bulk).unwrap();
    let tail = TailEss::estimate(&[&a, &b]).unwrap();
    assert_eq!(tail.chain_count(), 2);
    assert_eq!(tail.samples_per_chain(), 9);
    assert_eq!(tail.samples_per_split_chain(), 4);
    assert_eq!(tail.original_sample_count(), 18);
    assert_eq!(tail.sample_count(), 16);

    // Timing must match both original dimensions, even though splitting omits
    // one draw per chain. Fractional seconds must contribute to the rate.
    let elapsed = Duration::from_millis(2500);
    let timing = DiagnosticTiming::try_new(elapsed, 2, 9).unwrap();
    assert_relative_eq!(
        ess.per_second(Some(&timing)).unwrap(),
        ess.value() / 2.5,
        epsilon = 1e-14
    );
    assert_relative_eq!(
        tail.per_second(Some(&timing)).unwrap().unwrap(),
        tail.value().unwrap() / 2.5,
        epsilon = 1e-14
    );
    for (chains, samples) in [(1, 9), (2, 8)] {
        let mismatch = DiagnosticTiming::try_new(elapsed, chains, samples).unwrap();
        for error in [
            ess.per_second(Some(&mismatch)).unwrap_err(),
            tail.per_second(Some(&mismatch)).unwrap_err(),
        ] {
            assert!(matches!(
                error,
                DiagnosticTimingError::CountMismatch {
                    expected_chains: 2,
                    expected_samples_per_chain: 9,
                    actual_chains,
                    actual_samples_per_chain,
                    ..
                } if actual_chains == chains && actual_samples_per_chain == samples
            ));
            assert_eq!(
                error.to_string(),
                format!(
                    "timing covers {chains} chains of {samples} draws; estimator uses 2 chains of 9 draws"
                )
            );
        }
    }
}

#[test]
fn quantile_mcse_stays_finite_when_the_interval_width_overflows() {
    for (lower, upper, expected_mcse, expected_median) in [
        (-f64::MAX, f64::MAX, f64::MAX, 0.0),
        (-f64::MAX, f64::MAX * 0.5, f64::MAX * 0.75, -f64::MAX * 0.25),
    ] {
        let alternating = [lower, upper, lower, upper, lower, upper, lower, upper];
        let mcse = QuantileMcse::estimate(&[&alternating, &alternating], 0.5).unwrap();
        assert_eq!(
            mcse.interval().map(f64::to_bits),
            [lower, upper].map(f64::to_bits)
        );
        assert!((upper - lower).is_infinite());
        // These two-point samples put both uncertainty bounds at the endpoints;
        // their half-width and median remain representable in original units.
        assert_relative_eq!(
            mcse.value(),
            expected_mcse,
            max_relative = 2.0 * f64::EPSILON
        );
        assert_relative_eq!(
            mcse.quantile(),
            expected_median,
            max_relative = 2.0 * f64::EPSILON
        );
    }
}

#[test]
fn finite_range_and_original_units_survive_power_of_two_rescaling() {
    let a = [-1.0, 0.5, 0.75, 1.5, -0.5, 0.75, 1.5, 0.5];
    let b = [1.5, 0.75, 0.5, -1.0, 0.75, 0.5, -0.5, 1.5];
    let mean = EssEstimate::estimate(&[&a, &b], EssEstimator::Mean).unwrap();
    let mcse = MeanMcse::estimate(&[&a, &b]).unwrap();
    let quantile = QuantileMcse::estimate(&[&a, &b], 0.5).unwrap();
    for scale in [f64::from_bits(0x7fe0_0000_0000_0000), 2.0_f64.powi(-900)] {
        let scaled_a = a.map(|x| x * scale);
        let scaled_b = b.map(|x| x * scale);
        assert_relative_eq!(
            EssEstimate::estimate(&[&scaled_a, &scaled_b], EssEstimator::Mean)
                .unwrap()
                .value(),
            mean.value(),
            epsilon = 1e-12
        );
        assert_relative_eq!(
            MeanMcse::estimate(&[&scaled_a, &scaled_b]).unwrap().value() / scale,
            mcse.value(),
            epsilon = 1e-12
        );
        assert_relative_eq!(
            QuantileMcse::estimate(&[&scaled_a, &scaled_b], 0.5)
                .unwrap()
                .value()
                / scale,
            quantile.value(),
            epsilon = 1e-12
        );
    }
    let tiny = [0., 1., 2., 3., 0., 1., 2., 3.].map(|x| x * f64::from_bits(8));
    assert!(
        EssEstimate::estimate(&[&tiny, &tiny], EssEstimator::Mean)
            .unwrap()
            .value()
            .is_finite()
    );
    assert!(MeanMcse::estimate(&[&tiny, &tiny]).unwrap().value() > 0.0);
    let small = [0.0, 1e-200, 2e-200, 3e-200, 0.0, 1e-200, 2e-200, 3e-200];
    let large = [1e200, 2e200, 3e200, 4e200, 1e200, 2e200, 3e200, 4e200];
    assert!(matches!(
        EssEstimate::estimate(&[&small, &large], EssEstimator::Mean),
        Err(MonteCarloError::UnresolvedVariance {
            chain_index: 0,
            half: 0,
            ..
        })
    ));
}

#[test]
fn unresolved_variance_preserves_original_chain_and_half_in_ess_and_mcse() {
    for chain_index in 0..3 {
        for half in 0..2 {
            let mut chains = [[0., 1., 2., 3., 0., 1., 2., 3.]; 3];
            // The half varies, but its variance underflows at the common scale.
            // This must not be reported as constant data or assigned a finite ESS.
            let tiny = [0., 1., 2., 3.].map(|x| x * f64::MIN_POSITIVE);
            chains[chain_index][half * 4..(half + 1) * 4].copy_from_slice(&tiny);
            let borrowed: Vec<_> = chains.iter().map(<[f64; 8]>::as_slice).collect();
            let ess_error = EssEstimate::estimate(&borrowed, EssEstimator::Mean).unwrap_err();
            assert!(matches!(
                ess_error,
                MonteCarloError::UnresolvedVariance {
                    chain_index: actual_chain,
                    half: actual_half,
                    ..
                } if actual_chain == chain_index && actual_half == half
            ));
            assert_eq!(MeanMcse::estimate(&borrowed).unwrap_err(), ess_error);
            assert_eq!(
                ess_error.to_string(),
                format!("ESS variance is unresolved in chain {chain_index}, half {half}")
            );
            assert!(ess_error.source().is_none());
        }
    }
}

#[test]
fn odd_middle_draws_affect_original_variance_and_cutoffs_but_not_raw_ess() {
    let a = [0., 1., 3., 2., 100., 1., 0., 2., 3.];
    let b = [2., 0., 1., 3., -100., 0., 2., 3., 1.];
    let mut changed_a = a;
    let mut changed_b = b;
    changed_a[4] = 1.0;
    changed_b[4] = 2.0;
    let first = EssEstimate::estimate(&[&a, &b], EssEstimator::Mean).unwrap();
    let changed = EssEstimate::estimate(&[&changed_a, &changed_b], EssEstimator::Mean).unwrap();
    assert_eq!(first, changed);
    assert_eq!(first.sample_count(), 16);
    assert_eq!(first.original_sample_count(), 18);
    assert!(
        MeanMcse::estimate(&[&a, &b]).unwrap().value()
            > 10.0
                * MeanMcse::estimate(&[&changed_a, &changed_b])
                    .unwrap()
                    .value()
    );
    // Extreme middle draws move original-pool quantiles beyond retained data.
    // A split-first cutoff would incorrectly return a computable indicator ESS.
    assert_eq!(
        EssEstimate::estimate(&[&a, &b], EssEstimator::Quantile(0.01)),
        Err(MonteCarloError::DegenerateIndicator)
    );
    assert!(EssEstimate::estimate(&[&changed_a, &changed_b], EssEstimator::Quantile(0.01)).is_ok());
}

#[test]
fn unresolved_aggregate_variance_and_final_mcse_underflow_are_not_structural_constancy() {
    // One half has representable scaled variance at the subnormal floor;
    // averaging with constant halves loses it. The original pool is varying.
    let tiny_half = [0., 4.5e-162, 4.5e-162, 0., 0., 0., 0., 0.];
    let other = [1.; 8];
    assert_precision_error(
        EssEstimate::estimate(&[&tiny_half, &other], EssEstimator::Mean).unwrap_err(),
        MonteCarloError::NumericalFailure,
        "ESS or MCSE arithmetic is numerically unresolved",
    );
    let least = f64::from_bits(1);
    let alternating = [0., least, 0., least, 0., least, 0., least];
    assert!(EssEstimate::estimate(&[&alternating, &alternating], EssEstimator::Mean).is_ok());
    assert_precision_error(
        MeanMcse::estimate(&[&alternating, &alternating]).unwrap_err(),
        MonteCarloError::NumericalFailure,
        "ESS or MCSE arithmetic is numerically unresolved",
    );
    assert_precision_error(
        QuantileMcse::estimate(&[&alternating, &alternating], 0.5).unwrap_err(),
        MonteCarloError::NumericalFailure,
        "ESS or MCSE arithmetic is numerically unresolved",
    );
}

/// The separate calls remain the reference for error identity and all metadata.
/// Their numerical values are checked against the independent pinned corpus above.
fn check_shared(chains: &[&[f64]], probabilities: &[f64]) {
    let report = MultiChainDiagnostics::new(chains).unwrap();
    assert_eq!(report.split_rhat(), SplitRhat::estimate(chains));
    assert_eq!(
        report.combined_rhat(),
        CombinedRhat::estimate(chains).unwrap()
    );
    assert_eq!(
        report.pooled_ranks(),
        PooledRanks::from_chains(chains).unwrap()
    );
    assert_eq!(
        report.mean_ess(),
        EssEstimate::estimate(chains, EssEstimator::Mean)
    );
    assert_eq!(
        report.bulk_ess(),
        EssEstimate::estimate(chains, EssEstimator::Bulk)
    );
    assert_eq!(report.tail_ess(), TailEss::estimate(chains).unwrap());
    assert_eq!(report.mean_mcse(), MeanMcse::estimate(chains));
    for &p in probabilities {
        let result = report.quantile(p);
        assert_eq!(
            result.map(QuantileDiagnostics::ess),
            EssEstimate::estimate(chains, EssEstimator::Quantile(p))
        );
        let mcse = result.and_then(QuantileDiagnostics::mcse);
        let standalone = QuantileMcse::estimate(chains, p);
        assert_eq!(mcse, standalone);
        // PartialEq treats the two signs of zero as equal. The quantile and
        // interval endpoints must preserve the original total ordering too.
        let bits = |q: QuantileMcse| (q.quantile().to_bits(), q.interval().map(f64::to_bits));
        assert_eq!(mcse.map(bits), standalone.map(bits));
    }
}

#[test]
fn shared_diagnostics_keep_odd_middles_and_signed_zeros_in_their_respective_pools() {
    let a = [1.0, 0.0, -0.0, -2.0, 100.0, 1.0, -0.0, 2.0, 0.0];
    let b = [-0.0, -1.0, 3.0, 0.0, -100.0, -0.0, 2.0, 0.0, -1.0];
    let c = [4.0, 1.0, 3.0, -2.0, 0.0, 1.0, -0.0, 2.0, 3.0];
    for n in [8, 9] {
        check_shared(
            &[&a[..n], &b[..n], &c[..n]],
            &[
                0.01,
                0.05,
                0.05_f64.next_up(),
                0.25,
                0.5,
                0.75,
                0.95_f64.next_down(),
                0.95,
                1.0_f64.next_down(),
            ],
        );
    }
}

#[test]
fn shared_diagnostics_preserve_successful_components_when_other_estimates_fail() {
    let binary = [0., 1., 0., 1., 0., 1., 0., 1.];
    let chains: [&[f64]; 2] = [&binary, &binary];
    let report = MultiChainDiagnostics::new(&chains).unwrap();
    let lower = report.quantile(0.05).unwrap();
    assert_eq!(Ok(lower.ess()), report.tail_ess().lower());
    assert_eq!(
        lower.mcse(),
        Err(MonteCarloError::CollapsedQuantileInterval)
    );
    assert_eq!(
        report.quantile(0.95),
        Err(MonteCarloError::DegenerateIndicator)
    );
    for p in [0., 1., f64::NAN, f64::INFINITY] {
        assert_eq!(report.quantile(p), Err(MonteCarloError::InvalidProbability));
    }
    let mixed: [&[f64]; 2] = [&[1.; 8], &binary];
    let partial = MultiChainDiagnostics::new(&mixed).unwrap();
    assert!(partial.bulk_ess().is_ok());
    assert!(matches!(
        partial.combined_rhat().rank_normalized(),
        Err(SplitRhatError::ConstantSplitChain { chain_index: 0, .. })
    ));

    let tiny = [0., f64::from_bits(1), 0., f64::from_bits(1)];
    let inputs: [&[f64]; 2] = [&tiny, &tiny];
    let small = MultiChainDiagnostics::new(&inputs).unwrap();
    assert!(small.mean_ess().is_ok());
    assert_eq!(small.mean_mcse(), Err(MonteCarloError::NumericalFailure));
}

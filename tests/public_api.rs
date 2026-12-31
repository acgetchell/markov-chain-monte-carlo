//! Downstream compile contract for crate-root and scoped-prelude exports.

use core::convert::Infallible;

use approx::assert_relative_eq;
use markov_chain_monte_carlo::prelude::{self, by_value, delayed, in_place, testing};
use markov_chain_monte_carlo::{
    AdditiveTarget, Autocorrelation, AutocorrelationError, BinningAnalysis, BinningEstimate, Chain,
    ChainCheckpoint, ChainId, CombinedRhat, DelayedCommitLogProbMismatch, DelayedStep,
    DetailedBalanceBatchReport, DetailedBalanceConfig, DetailedBalanceDelayedTransition,
    DetailedBalanceDirection, DetailedBalanceError, DetailedBalanceFailure, DetailedBalanceReport,
    DetailedBalanceState, DiscreteProposalEndpoint, EssRateError, FoldedRankNormalizedSplitRhat,
    IntegratedAutocorrelationTime, InvalidThinningInterval, McmcError, Observable,
    ObservedDelayedStep, ObservedMutStep, OnlineStats, Proposal, ProposalBinsReport,
    ProposalDensityReport, ProposalMut, RankNormalizedSplitRhat, SampleBuffer, Sampler, SplitRhat,
    SplitRhatError, StatisticsError, Step, StepOutcome, StepRejectionReason, Target,
    ThinningInterval, Trace, TraceError, TraceRecord, TraceRecorder, TraceStepOutcome,
    TryObservable, TryObservedMutStepResult,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
#[cfg(feature = "serde")]
use serde_json::{Error as JsonError, json, to_value};

#[test]
fn erased_callbacks_are_observables() {
    let measure: &mut dyn FnMut(&i32) -> i32 = &mut |x| x + 1;
    assert_eq!(Observable::observe(measure, &2), 3);
    let try_measure: &mut dyn FnMut(&i32) -> Result<u32, &'static str> =
        &mut |x| u32::try_from(*x).map_err(|_| "negative");
    assert_eq!(TryObservable::try_observe(try_measure, &2), Ok(2));
    assert_eq!(
        TryObservable::try_observe(try_measure, &-1),
        Err("negative")
    );
}

#[test]
fn continuous_diagnostics_share_root_and_testing_types() {
    let density: Result<testing::ProposalDensityReport, testing::ProposalDensityError> =
        testing::verify_proposal_density(-1.0, -2.0, -1.0, 0.0);
    let density: ProposalDensityReport = density.unwrap();
    assert_eq!(density.residual().to_bits(), 0.0_f64.to_bits());
    assert_eq!(density.tolerance().to_bits(), 0.0_f64.to_bits());
    let bins: Result<testing::ProposalBinsReport, testing::ProposalBinsError> =
        testing::verify_proposal_bins(&[50, 50], &[0.5, 0.5], 0.01);
    let bins: ProposalBinsReport = bins.unwrap();
    assert_eq!(bins.max_residual().to_bits(), 0.0_f64.to_bits());
}

struct Smoke;

#[test]
fn additive_targets_borrow_non_clone_and_dynamic_components() {
    struct Offset(f64);
    impl Target<f64> for Offset {
        fn log_prob(&self, state: &f64) -> f64 {
            self.0 + state
        }
    }
    let model = Offset(2.0);
    let bias = Offset(3.0);
    {
        let dynamic: &dyn Target<f64> = &bias;
        let combined = AdditiveTarget::new(&model, dynamic);
        assert_relative_eq!(combined.log_prob(&4.0), 13.0);
        assert!(core::ptr::eq(*combined.primary(), &raw const model));
    }
    assert_relative_eq!(model.log_prob(&1.0), 3.0);
    assert_relative_eq!(bias.log_prob(&1.0), 4.0);
}

#[test]
fn invalid_selected_weights_retain_the_endpoint_sum() {
    for reverse in [false, true] {
        let valid = DiscreteProposalEndpoint::new(1.0, 2.0, 1);
        let invalid = DiscreteProposalEndpoint::new(4.0, 3.0, 1);
        let error = if reverse {
            by_value::DiscreteProposalRatio::from_endpoints(valid, invalid)
        } else {
            by_value::DiscreteProposalRatio::from_endpoints(invalid, valid)
        }
        .unwrap_err();
        match error {
            by_value::DiscreteProposalRatioError::InvalidForwardWeight {
                weight,
                weight_sum,
                ..
            } if !reverse => {
                assert_relative_eq!(weight, 4.0);
                assert_relative_eq!(weight_sum, 3.0);
            }
            by_value::DiscreteProposalRatioError::InvalidReverseWeight {
                weight,
                weight_sum,
                ..
            } if reverse => {
                assert_relative_eq!(weight, 4.0);
                assert_relative_eq!(weight_sum, 3.0);
            }
            other => panic!("wrong endpoint error: {other:?}"),
        }
        assert!(error.to_string().contains("endpoint weight sum 3"));
    }
}

impl Target<f64> for Smoke {
    fn log_prob(&self, _: &f64) -> f64 {
        0.0
    }
}

impl Proposal<f64> for Smoke {
    fn propose<R: Rng + ?Sized>(&self, current: &f64, _: &mut R) -> f64 {
        *current
    }
}

impl ProposalMut<f64> for Smoke {
    type Undo = ();
    type Info = ();

    fn propose_mut<R: Rng + ?Sized>(&mut self, _: &mut f64, _: &mut R) -> Option<Self::Undo> {
        Some(())
    }

    fn info(&self, _: &f64, _token: &Self::Undo) {}

    fn undo(&mut self, _: &mut f64, (): Self::Undo) {}
}

impl delayed::DelayedProposal<f64> for Smoke {
    type Plan = ();
    type Info = ();
    type Error = Infallible;

    fn propose_plan<R: Rng + ?Sized>(
        &mut self,
        _: &f64,
        _: &mut R,
    ) -> Result<Option<Self::Plan>, Self::Error> {
        Ok(Some(()))
    }

    fn proposed_log_prob<T: delayed::Target<f64> + ?Sized>(
        &self,
        state: &f64,
        (): &Self::Plan,
        target: &T,
    ) -> Result<f64, Self::Error> {
        Ok(target.log_prob(state))
    }

    fn info(&self, (): &Self::Plan) -> Self::Info {}

    fn commit<R: Rng + ?Sized>(
        &mut self,
        _: &mut f64,
        (): Self::Plan,
        _: &mut R,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[test]
fn downstream_exports_compile() {
    fn needs_target<T: prelude::Target<f64>>() {}
    fn needs_by_value<P: by_value::Proposal<f64>>() {}
    fn needs_in_place<P: in_place::ProposalMut<f64>>() {}
    fn needs_delayed<P: delayed::DelayedProposal<f64>>() {}
    fn needs_testing_target<T: testing::Target<f64>>() {}
    fn needs_testing_proposal<P: testing::Proposal<f64>>() {}
    fn needs_observable<O: Observable<f64, Output = f64>>(_: &mut O) {}

    needs_target::<Smoke>();
    needs_by_value::<Smoke>();
    needs_in_place::<Smoke>();
    needs_delayed::<Smoke>();
    needs_testing_target::<Smoke>();
    needs_testing_proposal::<Smoke>();

    let mut observable = |state: &f64| *state;
    needs_observable(&mut observable);

    let _: Option<AdditiveTarget<Smoke, Smoke>> = None;
    let _: Option<Chain<f64>> = None;
    let _: Option<ChainCheckpoint<f64>> = None;
    let _: Option<Step<()>> = None;
    let _: Option<DelayedStep<()>> = None;
    let _: Option<StepOutcome> = None;
    let _: Option<StepRejectionReason> = None;
    let _: Option<ChainId> = None;
    let _: Option<Trace> = None;
    let _: Option<TraceError> = None;
    let _: Option<TraceRecord> = None;
    let _: Option<TraceRecorder> = None;
    let _: Option<TraceStepOutcome> = None;
    let _: Option<Autocorrelation> = None;
    let _: Option<AutocorrelationError> = None;
    let _: Option<IntegratedAutocorrelationTime> = None;
    // Both public paths must expose the same diagnostic types.
    let _: Option<EssRateError> = None::<prelude::EssRateError>;
    let _: Option<SplitRhat> = None::<prelude::SplitRhat>;
    let _: Option<RankNormalizedSplitRhat> = None::<prelude::RankNormalizedSplitRhat>;
    let _: Option<SplitRhatError> = None::<prelude::SplitRhatError>;
    let _: Option<McmcError> = None;
    let _: Option<DelayedCommitLogProbMismatch> = None;
    let _: Option<DiscreteProposalEndpoint> = None;
    let _: Option<SampleBuffer<f64>> = None;
    let _: Option<Sampler<'_, f64, Smoke, Smoke, StdRng>> = None;
    let _: Option<ThinningInterval> = None;
    let _: Option<InvalidThinningInterval> = None;
    let _: Option<ObservedDelayedStep<(), f64>> = None;
    let _: Option<ObservedMutStep<(), f64>> = None;
    let _: Option<TryObservedMutStepResult<(), f64, Infallible>> = None;
    let _: Option<BinningAnalysis> = None;
    let _: Option<BinningEstimate> = None;
    let _: Option<OnlineStats> = None;
    let _: Option<StatisticsError> = None;
    let _: Option<DetailedBalanceConfig> = None;
    let _: Option<DetailedBalanceDirection> = None;
    let _: Option<DetailedBalanceError> = None;
    let _: Option<DetailedBalanceFailure> = None;
    let _: Option<DetailedBalanceDelayedTransition<'_, f64, ()>> = None;
    let _: Option<DetailedBalanceBatchReport> = None;
    let _: Option<DetailedBalanceReport> = None;
    let _: Option<DetailedBalanceState> = None;

    let _: Option<prelude::TraceRecorder> = None;
    let _: Option<prelude::Autocorrelation> = None;
    let _: Option<prelude::AutocorrelationError> = None;
    let _: Option<prelude::IntegratedAutocorrelationTime> = None;
    let _: Option<prelude::OnlineStats> = None;
    let _: Option<by_value::Step<()>> = None;
    let _: Option<by_value::ObservedStep<f64>> = None;
    let _: Option<by_value::DiscreteProposalRatio> = None;
    let _: Option<by_value::DiscreteProposalEndpoint> = None;
    let _: Option<by_value::TryObservedRunResult<f64, Infallible>> = None;
    let _: Option<in_place::Step<()>> = None;
    let _: Option<in_place::ObservedMutStep<(), f64>> = None;
    let _: Option<in_place::DiscreteProposalRatioError> = None;
    let _: Option<in_place::TryObservedRunResult<f64, Infallible>> = None;
    let _: Option<delayed::DelayedStep<()>> = None;
    let _: Option<delayed::ObservedDelayedStep<(), f64>> = None;
    let _: Option<delayed::DelayedStepError<Infallible>> = None;
    let _: Option<delayed::TryObservedDelayedStepResult<(), f64, Infallible, Infallible>> = None;
    let _: Option<delayed::TryObservedDelayedRunResult<f64, Infallible, Infallible>> = None;
    let _: Option<testing::DetailedBalanceConfig> = None;
    let _: Option<testing::DiscreteProposalRatio> = None;
    let _: Option<testing::DiscreteProposalEndpoint> = None;
}

#[test]
fn trace_diagnostics_keep_chain_boundaries_and_outlive_input_storage() {
    let (time, rhat, ranked_rhat) = {
        let mut trace = Trace::new(["energy"]).unwrap();
        // Nonconsecutive IDs in deliberately nonnumeric order ensure selection
        // follows caller identity. Interleaved rows must never become one ACF.
        let ids = [ChainId::new(41), ChainId::new(7)];
        for (index, (first, second)) in [1.0, 2.0, 3.0, 4.0]
            .into_iter()
            .zip([3.0, 4.0, 5.0, 6.0])
            .enumerate()
        {
            for (id, energy) in [(ids[0], first), (ids[1], second)] {
                trace
                    .push(TraceRecord::new(
                        id,
                        index + 1,
                        TraceStepOutcome::accepted(),
                        -energy,
                        vec![energy],
                    ))
                    .unwrap();
            }
        }
        let columns: Vec<Vec<_>> = ids
            .iter()
            .map(|&id| {
                trace
                    .observable_values(id, "energy")
                    .unwrap()
                    .copied()
                    .collect()
            })
            .collect();
        // ESS is translation-invariant and R-hat is chain-order-invariant,
        // so the summaries alone cannot detect swapped chain selections.
        assert_eq!(
            columns,
            [vec![1.0, 2.0, 3.0, 4.0], vec![3.0, 4.0, 5.0, 6.0]]
        );
        let time = Autocorrelation::estimate(&columns[0], 3)
            .unwrap()
            .integrated_time()
            .unwrap();
        let chains: Vec<_> = columns.iter().map(Vec::as_slice).collect();
        let rhat = prelude::SplitRhat::estimate(&chains).unwrap();
        let ranked_rhat: RankNormalizedSplitRhat =
            prelude::RankNormalizedSplitRhat::estimate(&chains).unwrap();
        (time, rhat, ranked_rhat)
    }; // All summaries remain usable after the trace and scratch columns drop.

    // Independently derived finite fixtures: tau=3/2, and split-half means
    // [1.5,3.5,3.5,5.5] give W=1/2 and B/n=8/3, hence Rhat^2=35/6.
    assert_eq!(time.sample_count(), 4);
    assert_relative_eq!(time.effective_sample_size(), 8.0 / 3.0, epsilon = 1e-14);
    assert_eq!(rhat.chain_count(), 2);
    assert_eq!(rhat.samples_per_chain(), 4);
    assert_eq!(rhat.samples_per_split_chain(), 2);
    assert_relative_eq!(rhat.value(), (35.0_f64 / 6.0).sqrt(), epsilon = 1e-14);
    // The rank-normalized summary uses the same original chain/count contract
    // and remains a distinct owned result. Independent numeric fixtures live
    // in tests/rank_normalized_rhat.rs; this is the downstream storage contract.
    assert_eq!(ranked_rhat.chain_count(), 2);
    assert_eq!(ranked_rhat.samples_per_chain(), 4);
    assert_eq!(ranked_rhat.samples_per_split_chain(), 2);
    assert!(ranked_rhat.value().is_finite());
}

#[test]
fn combined_diagnostic_survives_borrowed_input_buffers() {
    let report: CombinedRhat = {
        let a = vec![-1.0, 1.0, -2.0, 2.0, -1.0, 1.0, -2.0, 2.0];
        let b = vec![-10.0, 10.0, -20.0, 20.0, -10.0, 10.0, -20.0, 20.0];
        prelude::CombinedRhat::estimate(&[&a, &b]).unwrap()
    };
    let folded: FoldedRankNormalizedSplitRhat = report.folded().unwrap();
    let _: prelude::FoldedRankNormalizedSplitRhat = folded;
    assert_eq!(report.value(), Some(folded.value()));
    assert_eq!(report.samples_per_chain(), 8);
}

#[test]
fn precision_diagnostics_share_public_paths_and_outlive_borrowed_storage() {
    use markov_chain_monte_carlo::{
        DiagnosticTiming, DiagnosticTimingError, EssEstimate, EssEstimator, MeanMcse,
        MonteCarloError, MultiChainDiagnostics, QuantileDiagnostics, QuantileMcse, TailEss,
    };
    use std::time::Duration;

    let (mean, bulk, quantile, tail, mean_error, quantile_error, median) = {
        let a = vec![0., 1., 3., 2., 1., 0., 2., 3.];
        let b = vec![2., 0., 1., 3., 0., 2., 3., 1.];
        let chains: [&[f64]; 2] = [&a, &b];
        let method: EssEstimator = prelude::EssEstimator::Mean;
        let mean: EssEstimate = prelude::EssEstimate::estimate(&chains, method).unwrap();
        let bulk = EssEstimate::estimate(&chains, prelude::EssEstimator::Bulk).unwrap();
        let quantile = EssEstimate::estimate(&chains, EssEstimator::Quantile(0.5)).unwrap();
        let tail: TailEss = prelude::TailEss::estimate(&chains).unwrap();
        let mean_error: MeanMcse = prelude::MeanMcse::estimate(&chains).unwrap();
        let quantile_error: QuantileMcse = prelude::QuantileMcse::estimate(&chains, 0.5).unwrap();
        let report: MultiChainDiagnostics<'_> =
            prelude::MultiChainDiagnostics::new(&chains).unwrap();
        let median: QuantileDiagnostics = report.quantile(0.5).unwrap();
        (
            mean,
            bulk,
            quantile,
            tail,
            mean_error,
            quantile_error,
            median,
        )
    };
    let timing: DiagnosticTiming =
        prelude::DiagnosticTiming::try_new(Duration::from_secs(2), 2, 8).unwrap();
    for estimate in [mean, bulk, quantile] {
        let _: prelude::EssEstimate = estimate;
        assert_eq!(estimate.original_sample_count(), 16);
        assert_eq!(estimate.sample_count(), 16);
        assert_relative_eq!(estimate.relative(), estimate.value() / 16.0);
        assert_relative_eq!(
            estimate.per_second(Some(&timing)).unwrap(),
            estimate.value() / 2.0
        );
    }
    let _: prelude::TailEss = tail;
    let _: prelude::MeanMcse = mean_error;
    let _: prelude::QuantileMcse = quantile_error;
    let _: prelude::QuantileDiagnostics = median;
    assert_eq!(median.ess(), quantile);
    assert_eq!(median.mcse(), Ok(quantile_error));
    assert_eq!(mean_error.effective_sample_size(), &mean);
    assert_eq!(quantile_error.effective_sample_size(), &quantile);
    assert!(mean_error.value() > 0.0);
    assert!(quantile_error.value() > 0.0);
    assert_eq!(tail.original_sample_count(), 16);
    assert_eq!(tail.samples_per_split_chain(), 4);
    assert_eq!(tail.upper(), Err(MonteCarloError::DegenerateIndicator));
    assert_eq!(tail.per_second(Some(&timing)).unwrap(), None);
    let error: DiagnosticTimingError = bulk.per_second(None).unwrap_err();
    let _: prelude::DiagnosticTimingError = error;
    assert_eq!(error, DiagnosticTimingError::MissingTiming);
    let error: MonteCarloError = tail.upper().unwrap_err();
    let _: prelude::MonteCarloError = error;
}

#[test]
fn dynamically_dispatched_targets_work_across_public_workflows() {
    let target_impl = Smoke;
    let target: &dyn Target<f64> = &target_impl;
    let mut rng = StdRng::seed_from_u64(9);

    let mut by_value =
        Sampler::from_state(0.0, target, Smoke, &mut rng).expect("flat target is valid");
    let step = by_value.step().expect("identity proposal is valid");
    assert_eq!(step.outcome(), StepOutcome::Accepted);
    assert_eq!(by_value.chain_ref().accepted(), 1);

    let mut chain = Chain::new(0.0, target).expect("flat target is valid");
    let mut in_place = Smoke;
    let step = chain
        .step_mut(target, &mut in_place, &mut rng)
        .expect("identity in-place proposal is valid");
    assert_eq!(step.outcome(), StepOutcome::Accepted);
    assert_eq!(chain.accepted(), 1);

    let mut delayed = Smoke;
    let step = chain
        .step_delayed_checked(target, &mut delayed, &mut rng)
        .expect("identity delayed proposal is valid");
    assert_eq!(step.outcome(), StepOutcome::Accepted);
    assert_eq!(chain.accepted(), 2);

    let config = DetailedBalanceConfig::new(1, 0.0, 1).expect("valid diagnostic config");
    let report = testing::verify_detailed_balance(&0.0, &0.0, target, &Smoke, &mut rng, config)
        .expect("identity proposals have balanced unit flow");
    assert_eq!(report.forward_hits, 1);
    assert_eq!(report.reverse_hits, 1);
    assert_relative_eq!(report.forward_log_transition, 0.0);
    assert_relative_eq!(report.reverse_log_transition, 0.0);
    assert_relative_eq!(report.log_balance_residual, 0.0);
}

#[cfg(feature = "serde")]
#[test]
fn sampler_serializes_as_canonical_checkpoint() -> Result<(), JsonError> {
    let target = Smoke;
    let mut rng = StdRng::seed_from_u64(4);
    let chain = Chain::from_checkpoint(ChainCheckpoint::new(1.0, 3, 7), &target)
        .expect("Smoke target always returns a finite log-probability");
    let mut sampler = Sampler::new(chain, &target, Smoke, &mut rng)
        .expect("Smoke target always returns a finite log-probability");
    let _ = sampler.step().expect("identity proposal is valid");

    let checkpoint = to_value(&sampler)?;

    assert_eq!(
        checkpoint,
        json!({"state": 1.0, "accepted": 4, "rejected": 7})
    );
    let checkpoint: ChainCheckpoint<f64> = serde_json::from_value(checkpoint)?;
    let restored = Chain::from_checkpoint(checkpoint, &target)
        .expect("serialized checkpoint retains a valid state");
    assert_eq!(restored.state().to_bits(), 1.0_f64.to_bits());
    assert_eq!(restored.accepted(), 4);
    assert_eq!(restored.rejected(), 7);
    Ok(())
}

//! Public telemetry contracts for completed and failed delayed attempts.

use std::{assert_matches, cell::Cell};

use markov_chain_monte_carlo::prelude::delayed::{
    Chain, DelayedAttemptResult, DelayedProposal, DelayedStepError, DiscreteProposalRatio,
    McmcError, Sampler, Target,
};
use rand::{Rng, SeedableRng, rngs::StdRng};

struct LogWeight;

impl Target<f64> for LogWeight {
    fn log_prob(&self, state: &f64) -> f64 {
        *state
    }
}

#[derive(Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Family {
    Grow,
    Shrink,
}

// A caller can move metadata out of the failure without implementing Clone.
#[derive(Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MoveInfo {
    id: u32,
    family: Family,
    ratio: DiscreteProposalRatio,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attempt {
    PlanError,
    NoPlan,
    ScoreError,
    InvalidScore,
    RatioError,
    InvalidRatio,
    CommitError,
    Mismatch,
    Accept,
    Reject,
}

struct Moves {
    attempt: Attempt,
    id: u32,
    captures: Cell<usize>,
}

impl Moves {
    const fn new(attempt: Attempt) -> Self {
        Self {
            attempt,
            id: 0,
            captures: Cell::new(0),
        }
    }

    fn ratio(&self) -> DiscreteProposalRatio {
        let reverse = if self.attempt == Attempt::Reject {
            0
        } else {
            2
        };
        DiscreteProposalRatio::from_counts(2, reverse).unwrap()
    }
}

impl DelayedProposal<f64> for Moves {
    type Plan = u32;
    type Info = MoveInfo;
    type Error = Attempt;

    fn propose_plan<R: Rng + ?Sized>(
        &mut self,
        _: &f64,
        _: &mut R,
    ) -> Result<Option<u32>, Attempt> {
        self.id += 1;
        match self.attempt {
            Attempt::PlanError => Err(self.attempt),
            Attempt::NoPlan => Ok(None),
            _ => Ok(Some(self.id)),
        }
    }

    fn no_plan_info(&mut self) -> Option<MoveInfo> {
        self.id.is_multiple_of(2).then(|| MoveInfo {
            id: self.id,
            family: Family::Shrink,
            ratio: self.ratio(),
        })
    }

    fn proposed_log_prob<T: Target<f64> + ?Sized>(
        &self,
        _: &f64,
        _: &u32,
        target: &T,
    ) -> Result<f64, Attempt> {
        match self.attempt {
            Attempt::ScoreError => Err(self.attempt),
            Attempt::InvalidScore => Ok(f64::NAN),
            _ => Ok(target.log_prob(&1.0)),
        }
    }

    fn log_q_ratio(&self, _: &f64, _: &u32) -> Result<f64, Attempt> {
        match self.attempt {
            Attempt::RatioError => Err(self.attempt),
            Attempt::InvalidRatio => Ok(f64::INFINITY),
            _ => Ok(self.ratio().log_q_ratio()),
        }
    }

    fn info(&self, plan: &u32) -> MoveInfo {
        self.captures.set(self.captures.get() + 1);
        MoveInfo {
            id: *plan,
            family: Family::Grow,
            ratio: self.ratio(),
        }
    }

    fn commit<R: Rng + ?Sized>(
        &mut self,
        state: &mut f64,
        _: u32,
        _: &mut R,
    ) -> Result<(), Attempt> {
        if self.attempt == Attempt::CommitError {
            return Err(self.attempt);
        }
        *state = if self.attempt == Attempt::Mismatch {
            2.0
        } else {
            1.0
        };
        Ok(())
    }
}

#[test]
fn failed_attempts_retain_only_their_own_plan_and_match_ordinary_steps() {
    for checked in [false, true] {
        let mut rng = StdRng::seed_from_u64(42);
        let mut reference_rng = StdRng::seed_from_u64(42);
        let mut sampler =
            Sampler::from_state(0.0, &LogWeight, Moves::new(Attempt::Accept), &mut rng).unwrap();
        let mut reference = Sampler::from_state(
            0.0,
            &LogWeight,
            Moves::new(Attempt::Accept),
            &mut reference_rng,
        )
        .unwrap();
        let mut captures = 0;
        for action in [
            Attempt::ScoreError,
            Attempt::PlanError,
            Attempt::InvalidScore,
            Attempt::RatioError,
            Attempt::InvalidRatio,
            Attempt::CommitError,
            Attempt::NoPlan,
            Attempt::NoPlan,
            Attempt::Reject,
            Attempt::Accept,
        ] {
            sampler.proposal_mut().attempt = action;
            reference.proposal_mut().attempt = action;
            let result: DelayedAttemptResult<MoveInfo, Attempt> = if checked {
                sampler.step_delayed_checked_with_error_info()
            } else {
                sampler.step_delayed_with_error_info()
            };
            let expected = if checked {
                reference.step_delayed_checked()
            } else {
                reference.step_delayed()
            };
            if !matches!(action, Attempt::PlanError | Attempt::NoPlan) {
                captures += 1;
            }
            assert_eq!(sampler.proposal_ref().captures.get(), captures);
            match result {
                Ok(step) => assert_eq!(Ok(step), expected),
                Err(failure) => {
                    let original = expected.unwrap_err();
                    assert_eq!(failure.error(), &original);
                    let id = (action != Attempt::PlanError).then_some(sampler.proposal_ref().id);
                    assert_eq!(failure.info().map(|info| info.id), id);
                    let (cause, info) = failure.into_parts();
                    assert_eq!(cause, original);
                    assert_eq!(info.map(|value| value.id), id);
                    assert_eq!(sampler.chain_ref().total_steps(), 0);
                }
            }
            assert_eq!(
                sampler.chain_ref().checkpoint(),
                reference.chain_ref().checkpoint()
            );
            assert_eq!(
                sampler.chain_ref().log_prob(),
                reference.chain_ref().log_prob()
            );
        }
        assert_eq!(reference.proposal_ref().captures.get(), 3);
        assert_eq!(
            (
                sampler.chain_ref().accepted(),
                sampler.chain_ref().rejected()
            ),
            (1, 3)
        );
        assert_eq!(rng.next_u64(), reference_rng.next_u64());
    }
}

#[test]
fn checked_failure_retains_metadata_after_snapshot_rollback() {
    let mut rng = StdRng::seed_from_u64(9);
    let mut chain = Chain::new(0.0, &LogWeight).unwrap();
    let mut proposal = Moves::new(Attempt::Mismatch);
    let failure = chain
        .step_delayed_checked_with_error_info(&LogWeight, &mut proposal, &mut rng)
        .unwrap_err();
    assert_matches!(
        failure.error(),
        DelayedStepError::Mcmc(McmcError::InconsistentDelayedCommitLogProb { .. })
    );
    assert_eq!(failure.info().unwrap().id, 1);
    assert_eq!(*chain.state(), 0.0);
    assert_eq!(chain.log_prob(), 0.0);
    assert_eq!(chain.total_steps(), 0);
    proposal.attempt = Attempt::Accept;
    let next = chain
        .step_delayed_with_error_info(&LogWeight, &mut proposal, &mut rng)
        .unwrap();
    assert_eq!(next.info().unwrap().id, 2);
    assert_eq!(chain.accepted(), 1);
}

#[test]
fn invalid_current_score_precedes_plan_and_capture() {
    struct Invalid;
    impl Target<f64> for Invalid {
        fn log_prob(&self, _: &f64) -> f64 {
            f64::NAN
        }
    }

    let mut rng = StdRng::seed_from_u64(12);
    let mut chain = Chain::new(0.0, &LogWeight).unwrap();
    let mut proposal = Moves::new(Attempt::Accept);
    for checked in [false, true] {
        let result = if checked {
            chain.step_delayed_checked_with_error_info(&Invalid, &mut proposal, &mut rng)
        } else {
            chain.step_delayed_with_error_info(&Invalid, &mut proposal, &mut rng)
        };
        assert_eq!(
            result.unwrap_err().into_parts(),
            (DelayedStepError::Mcmc(McmcError::NanCurrentLogProb), None)
        );
    }
    assert_eq!(
        (proposal.id, proposal.captures.get(), chain.total_steps()),
        (0, 0, 0)
    );
}

#[cfg(feature = "serde")]
mod transport {
    use markov_chain_monte_carlo::{DiscreteProposalEndpoint, Step, StepOutcome};
    use serde_json::{from_slice, from_value, json, to_value, to_vec};

    use super::*;

    fn round_trip(step: &Step<MoveInfo>) -> Step<MoveInfo> {
        let bytes = to_vec(step).unwrap();
        let restored: Step<MoveInfo> = from_slice(&bytes).unwrap();
        assert_eq!(restored.outcome(), step.outcome());
        assert_eq!(restored.info(), step.info());
        assert_eq!(
            restored.log_prob_before().to_bits(),
            step.log_prob_before().to_bits()
        );
        assert_eq!(
            restored.log_prob_after().map(f64::to_bits),
            step.log_prob_after().map(f64::to_bits)
        );
        assert_eq!(
            restored.log_alpha().map(f64::to_bits),
            step.log_alpha().map(f64::to_bits)
        );
        restored
    }

    #[test]
    fn typed_history_preserves_all_outcomes_and_zero_reverse_support() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut sampler =
            Sampler::from_state(-0.0, &LogWeight, Moves::new(Attempt::NoPlan), &mut rng).unwrap();
        for present in [false, true] {
            let step = round_trip(&sampler.step_delayed().unwrap());
            assert_eq!(step.outcome(), StepOutcome::NoProposal);
            assert_eq!(step.info().is_some(), present);
        }
        sampler.proposal_mut().attempt = Attempt::Accept;
        let step = round_trip(&sampler.step_delayed().unwrap());
        assert_eq!(step.outcome(), StepOutcome::Accepted);
        assert_eq!(step.log_prob_after(), Some(1.0));
        sampler.proposal_mut().attempt = Attempt::Reject;
        let step = round_trip(&sampler.step_delayed().unwrap());
        assert_eq!(step.outcome(), StepOutcome::RejectedProposal);
        assert_eq!(step.log_alpha(), Some(f64::NEG_INFINITY));
        assert_eq!(step.info().unwrap().ratio.log_q_ratio(), f64::NEG_INFINITY);
    }

    #[test]
    fn zero_mass_start_preserves_infinite_acceptance_and_indeterminate_rejection() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut sampler = Sampler::from_state(
            f64::NEG_INFINITY,
            &LogWeight,
            Moves::new(Attempt::Reject),
            &mut rng,
        )
        .unwrap();
        let rejected = round_trip(&sampler.step_delayed().unwrap());
        assert!(rejected.log_alpha().unwrap().is_nan());
        sampler.proposal_mut().attempt = Attempt::Accept;
        let accepted = round_trip(&sampler.step_delayed().unwrap());
        assert_eq!(accepted.log_alpha(), Some(f64::INFINITY));
    }

    #[test]
    fn overflow_with_zero_reverse_support_preserves_a_rejected_nan() {
        struct Extreme;
        impl Target<f64> for Extreme {
            fn log_prob(&self, state: &f64) -> f64 {
                f64::MAX.copysign(*state)
            }
        }
        let mut rng = StdRng::seed_from_u64(4);
        let mut sampler =
            Sampler::from_state(-1.0, &Extreme, Moves::new(Attempt::Reject), &mut rng).unwrap();
        let step = round_trip(&sampler.step_delayed().unwrap());
        assert_eq!(step.outcome(), StepOutcome::RejectedProposal);
        assert!(step.log_alpha().unwrap().is_nan());
    }

    #[test]
    fn endpoint_weights_are_exact_and_both_roles_are_checked() {
        let ratio = DiscreteProposalRatio::from_endpoints(
            DiscreteProposalEndpoint::new(1.0_f64.next_down(), 1.0, 5),
            DiscreteProposalEndpoint::new(0.0, 2.0, 3),
        )
        .unwrap();
        let restored: DiscreteProposalRatio = from_slice(&to_vec(&ratio).unwrap()).unwrap();
        assert_eq!(restored, ratio);
        assert_eq!(restored.log_q_ratio(), f64::NEG_INFINITY);
        for (side, field, bits) in [
            ("forward", "site_count", 0),
            ("forward", "selected_weight_bits", 0),
            ("reverse", "total_weight_bits", f64::NAN.to_bits()),
            ("reverse", "selected_weight_bits", 3.0_f64.to_bits()),
        ] {
            let mut payload = to_value(ratio).unwrap();
            payload[side][field] = json!(bits);
            assert!(from_value::<DiscreteProposalRatio>(payload).is_err());
        }
    }

    #[test]
    fn malformed_outcome_fields_and_impossible_scores_are_rejected() {
        let accepted =
            json!({"Accepted": {"info": null, "log_prob_after_bits": 0, "log_alpha_bits": 0}});
        let record = |outcome| json!({"log_prob_before_bits": 0, "outcome": outcome});
        let bad = |payload| assert!(from_value::<Step<Option<u32>>>(payload).is_err());
        assert!(from_value::<Step<Option<u32>>>(record(accepted.clone())).is_ok());
        for field in ["info", "log_prob_after_bits", "log_alpha_bits"] {
            let mut missing = accepted.clone();
            missing["Accepted"].as_object_mut().unwrap().remove(field);
            bad(record(missing));
        }
        for invalid in [f64::NAN, f64::INFINITY] {
            let mut current = record(accepted.clone());
            current["log_prob_before_bits"] = json!(invalid.to_bits());
            bad(current);
        }
        for (field, value) in [
            ("log_prob_after_bits", f64::NEG_INFINITY),
            ("log_prob_after_bits", f64::INFINITY),
            ("log_alpha_bits", f64::NEG_INFINITY),
            ("log_alpha_bits", f64::NAN),
        ] {
            let mut invalid = accepted.clone();
            invalid["Accepted"][field] = json!(value.to_bits());
            bad(record(invalid));
        }
        let negative = (-1.0_f64).to_bits();
        for outcome in [
            accepted,
            json!({"RejectedProposal": {"info": 1, "log_alpha_bits": negative}}),
        ] {
            let mut impossible = record(outcome);
            impossible["log_prob_before_bits"] = json!(f64::NEG_INFINITY.to_bits());
            bad(impossible);
        }
        bad(record(
            json!({"RejectedProposal": {"info": 1, "log_alpha_bits": f64::NAN.to_bits()}}),
        ));
        bad(record(
            json!({"RejectedProposal": {"info": 1, "log_alpha_bits": 0}}),
        ));
        bad(record(
            json!({"RejectedProposal": {"log_alpha_bits": negative}}),
        ));
        bad(record(
            json!({"RejectedProposal": {"info": 1, "log_alpha_bits": negative, "log_prob_after_bits": 0}}),
        ));
        bad(record(
            json!({"NoProposal": {"info": "Absent", "log_alpha_bits": negative}}),
        ));
        for info in [json!("Absent"), json!({"Present": null})] {
            let payload = record(json!({"NoProposal": {"info": info}}));
            let decoded: Step<()> = from_value(payload.clone()).unwrap();
            assert_eq!(decoded.info().is_some(), info.is_object());
            assert_eq!(to_value(decoded).unwrap(), payload);
        }
    }
}

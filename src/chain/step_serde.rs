//! Checked transport for completed transitions and discrete proposal metadata.
//! JSON numbers cannot express non-finite floats. Store the original bits for
//! every log value and endpoint weight, without changing the caller's metadata.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use super::{Step, StepDetails};
use crate::{DiscreteProposalEndpoint, DiscreteProposalRatio};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record<I> {
    log_prob_before_bits: u64,
    outcome: Outcome<I>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Outcome<I> {
    NoProposal {
        info: OptionalInfo<I>,
    },
    Accepted {
        // Require the field even if I itself is Option<T>.
        #[serde(deserialize_with = "Deserialize::deserialize")]
        info: I,
        log_prob_after_bits: u64,
        log_alpha_bits: u64,
    },
    RejectedProposal {
        #[serde(deserialize_with = "Deserialize::deserialize")]
        info: I,
        log_alpha_bits: u64,
    },
}

// Option<()> and nested options otherwise conflate absent and null metadata.
#[derive(Serialize, Deserialize)]
enum OptionalInfo<I> {
    Absent,
    Present(I),
}

impl<I: Serialize> Serialize for Step<I> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let outcome = match &self.details {
            StepDetails::NoProposal { info } => Outcome::NoProposal {
                info: info
                    .as_ref()
                    .map_or(OptionalInfo::Absent, OptionalInfo::Present),
            },
            StepDetails::Accepted {
                info,
                log_prob_after,
                log_alpha,
            } => Outcome::Accepted {
                info,
                log_prob_after_bits: log_prob_after.to_bits(),
                log_alpha_bits: log_alpha.to_bits(),
            },
            StepDetails::RejectedProposal { info, log_alpha } => Outcome::RejectedProposal {
                info,
                log_alpha_bits: log_alpha.to_bits(),
            },
        };
        Record {
            log_prob_before_bits: self.log_prob_before.to_bits(),
            outcome,
        }
        .serialize(serializer)
    }
}

impl<'de, I: Deserialize<'de>> Deserialize<'de> for Step<I> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let record = Record::deserialize(deserializer)?;
        let before = f64::from_bits(record.log_prob_before_bits);
        if before.is_nan() || before == f64::INFINITY {
            return Err(D::Error::custom("invalid pre-step log probability"));
        }
        match record.outcome {
            Outcome::NoProposal { info } => {
                let info = match info {
                    OptionalInfo::Absent => None,
                    OptionalInfo::Present(value) => Some(value),
                };
                Ok(Self::no_proposal(info, before))
            }
            Outcome::Accepted {
                info,
                log_prob_after_bits,
                log_alpha_bits,
            } => {
                let after = f64::from_bits(log_prob_after_bits);
                let alpha = f64::from_bits(log_alpha_bits);
                // Moving out of zero mass can only accept with a +inf ratio.
                if !after.is_finite()
                    || alpha.is_nan()
                    || alpha == f64::NEG_INFINITY
                    || (before == f64::NEG_INFINITY && alpha != f64::INFINITY)
                {
                    return Err(D::Error::custom("invalid accepted-step log values"));
                }
                Ok(Self::accepted_proposal(info, before, after, alpha))
            }
            Outcome::RejectedProposal {
                info,
                log_alpha_bits,
            } => {
                let alpha = f64::from_bits(log_alpha_bits);
                // A rejected NaN can arise from -inf - (-inf), or from an
                // overflowing positive difference plus a -inf correction.
                if alpha >= 0.0
                    || (before == f64::NEG_INFINITY && !alpha.is_nan())
                    || (alpha.is_nan() && (f64::MAX - before).is_finite())
                {
                    return Err(D::Error::custom("invalid rejected-step log ratio"));
                }
                Ok(Self::rejected_proposal(info, before, alpha))
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Endpoint {
    selected_weight_bits: u64,
    total_weight_bits: u64,
    site_count: usize,
}

impl Endpoint {
    const fn into_endpoint(self) -> DiscreteProposalEndpoint {
        DiscreteProposalEndpoint::new(
            f64::from_bits(self.selected_weight_bits),
            f64::from_bits(self.total_weight_bits),
            self.site_count,
        )
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ratio {
    forward: Endpoint,
    reverse: Endpoint,
}

impl Serialize for DiscreteProposalRatio {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Ratio {
            forward: Endpoint {
                selected_weight_bits: self.forward_weight().to_bits(),
                total_weight_bits: self.forward_weight_sum().to_bits(),
                site_count: self.forward_site_count(),
            },
            reverse: Endpoint {
                selected_weight_bits: self.reverse_weight().to_bits(),
                total_weight_bits: self.reverse_weight_sum().to_bits(),
                site_count: self.reverse_site_count(),
            },
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for DiscreteProposalRatio {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ratio = Ratio::deserialize(deserializer)?;
        Self::from_endpoints(ratio.forward.into_endpoint(), ratio.reverse.into_endpoint())
            .map_err(D::Error::custom)
    }
}

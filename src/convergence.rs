//! Classical, rank-normalized, folded, and combined R-hat for finite scalar chains.
//!
//! [`SplitRhat`] compares within-half and between-half variation, while
//! [`RankNormalizedSplitRhat`] applies the same ratio to pooled normal scores.
//! [`CombinedRhat`] preserves that component and [`FoldedRankNormalizedSplitRhat`].
//! Start with [`CombinedRhat::estimate`] to inspect location and scale disagreement
//! together; its maximum is available only when both components succeed.
//! [`SplitRhatError`] keeps invalid and unresolved inputs explicit. These types are
//! re-exported at the crate root and in [`crate::prelude`], without optional features.

use std::{error::Error, fmt};

use crate::{
    numerics::{CompensatedSum, compensated_sum, count_as_f64, inverse_normal_lower_tail},
    ranks::{adjacent_order_statistics, max_ranked_samples, rank_transform, sorted_draws},
};

/// Invalid input or an unavailable component of a split R-hat diagnostic.
///
/// Every `chain_index` is a zero-based position in the supplied slice, not a
/// [`crate::ChainId`]. Keep the identifiers alongside those slices when reporting
/// failures for a [`crate::Trace`]. A `half` of zero selects the first half and
/// one selects the last half; sample indices refer to the original unsplit chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SplitRhatError {
    /// At least two original chains are required, before splitting.
    #[non_exhaustive]
    InsufficientChains {
        /// Number of original chains.
        count: usize,
    },
    /// Every original chain needs at least four samples.
    #[non_exhaustive]
    InsufficientSamples {
        /// Index of the short chain in the input slice.
        chain_index: usize,
        /// Number of samples in that chain.
        count: usize,
    },
    /// Chains must have equal lengths; no implicit trimming is performed.
    #[non_exhaustive]
    UnequalLengths {
        /// Index of the chain with a different length.
        chain_index: usize,
        /// Length of the first chain.
        expected: usize,
        /// Length of this chain.
        actual: usize,
    },
    /// A sample is NaN or infinite, including an otherwise unused middle draw.
    #[non_exhaustive]
    NonFiniteSample {
        /// Index of the original chain.
        chain_index: usize,
        /// Index within that original chain.
        sample_index: usize,
    },
    /// A split half has no variation in the component being estimated.
    ///
    /// For [`FoldedRankNormalizedSplitRhat`], this refers to absolute deviations:
    /// varying original draws can fold to a constant half. Constancy does not
    /// establish whether an observable is structurally constant or a chain is stuck.
    #[non_exhaustive]
    ConstantSplitChain {
        /// Index of the original chain.
        chain_index: usize,
        /// Zero for the first half, one for the second.
        half: usize,
    },
    /// A nonconstant half's variance is not positive and finite after scaling.
    ///
    /// Unlike [`Self::ConstantSplitChain`], the component's half values do vary.
    /// Extreme scale differences can make that variation numerically unresolved.
    #[non_exhaustive]
    UnresolvedVariance {
        /// Index of the original chain containing the unresolved half.
        chain_index: usize,
        /// Zero for the first half, one for the second.
        half: usize,
    },
    /// The final R-hat estimate is not representable as a positive finite value.
    ///
    /// Every half passed the individual variance checks before this failure.
    NumericalFailure,
    /// Overflow avoidance during folding would lose a nonzero subnormal bit.
    ///
    /// Common halving cannot exactly represent the pooled median or an original
    /// draw, including an odd middle draw. The folded component is unavailable;
    /// the original draws remain valid. [`CombinedRhat::folded`] preserves this
    /// error while [`CombinedRhat::value`] returns `None`.
    UnresolvedFolding,
    /// The shared diagnostic workspace would exceed `2^50` retained draws, or the
    /// pooled original or retained workspace would exceed the platform allocation limit.
    /// The precision bound keeps average ranks and the
    /// fractional offsets in the normal-score transform exactly representable.
    ///
    /// Rank-based estimators, multi-chain ESS and MCSE share this check.
    /// [`crate::MultiChainDiagnostics`] also applies the indexed rank limit to
    /// the original pool, including the middle draws of odd-length chains.
    /// [`SplitRhat::estimate`] does not rank observations.
    #[non_exhaustive]
    TooManyRankedSamples {
        /// Number of original chains whose retained samples would be pooled.
        chain_count: usize,
        /// Retained draws per half; each original chain contributes two halves.
        samples_per_split_chain: usize,
        /// Maximum pooled retained count: the smaller of `2^50` and the indexed workspace capacity.
        max_retained_samples: usize,
    },
}

impl fmt::Display for SplitRhatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientChains { count } => {
                write!(f, "at least two original chains are required, got {count}")
            }
            Self::InsufficientSamples { chain_index, count } => {
                write!(
                    f,
                    "chain {chain_index} needs at least four samples, got {count}"
                )
            }
            Self::UnequalLengths {
                chain_index,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "chain {chain_index} has {actual} samples; expected {expected}"
                )
            }
            Self::NonFiniteSample {
                chain_index,
                sample_index,
            } => {
                write!(f, "chain {chain_index} sample {sample_index} is not finite")
            }
            Self::ConstantSplitChain { chain_index, half } => {
                write!(f, "chain {chain_index} half {half} is constant")
            }
            Self::UnresolvedVariance { chain_index, half } => write!(
                f,
                "chain {chain_index} half {half} has varying samples but its variance is unresolved after scaling"
            ),
            Self::NumericalFailure => {
                f.write_str("final split R-hat estimate is not positive and finite")
            }
            Self::UnresolvedFolding => {
                f.write_str("folding requires scaling that would lose subnormal precision")
            }
            Self::TooManyRankedSamples {
                chain_count,
                samples_per_split_chain,
                max_retained_samples,
            } => write!(
                f,
                "pooling {chain_count} chains with {samples_per_split_chain} samples per half exceeds the limit of {max_retained_samples} retained draws or overflows an original or retained pooled sample count"
            ),
        }
    }
}

impl Error for SplitRhatError {}

/// Center each equal-length half at its own first sample using the common
/// scale. Keep both passes in sample order within each half.
fn half_moments<const WIDTH: usize>(
    halves: [&[f64]; WIDTH],
    scaled: impl Fn(f64, f64) -> f64,
) -> [(f64, f64); WIDTH] {
    let len = halves[0].len();
    let n = count_as_f64(len);
    let mut sums = [CompensatedSum::default(); WIDTH];
    for i in 0..len {
        for (half, sum) in halves.iter().zip(&mut sums) {
            sum.add(scaled(half[i], half[0]));
        }
    }
    let means = sums.map(|sum| sum.total() / n);
    let mut squares = [CompensatedSum::default(); WIDTH];
    for i in 0..len {
        for ((half, mean), sum) in halves.iter().zip(means).zip(&mut squares) {
            let residual = scaled(half[i], half[0]) - mean;
            sum.add(residual * residual);
        }
    }
    std::array::from_fn(|i| (means[i], squares[i].total() / (n - 1.0)))
}

/// Classical split potential scale reduction statistic for one scalar observable.
///
/// Use [`Self::estimate`] to compare chains for location disagreement or drift.
/// The result owns a scalar estimate and count metadata; it does not borrow or
/// retain the input observations. Inspect it with [`Self::value`], and use
/// [`crate::IntegratedAutocorrelationTime::effective_sample_size`] separately
/// for single-chain mean precision. Both diagnostics are available without
/// enabling any Cargo feature.
///
/// Supply at least two independently initialized original chains targeting the
/// same distribution, with the same observable, units, recording interval, and
/// warmup policy. Discard warmup first, preserve time order, and retain rejected
/// steps and no-proposal self-loops. Scalar slices cannot verify those assumptions.
///
/// Each chain is split into first and last halves of length `n = floor(N/2)`;
/// the middle draw of an odd-length chain is omitted. With `m = 2 * chains`,
/// let `W` be the mean unbiased within-half sample variance, and `B = n` times
/// the unbiased sample variance of the half means. Return
/// `sqrt(((n-1)/n * W + B/n) / W)`. Values below one are retained.
/// See the [classical split R-hat definition](https://mc-stan.org/docs/2_29/reference-manual/notation-for-samples-chains-and-draws.html).
///
/// This raw-moment estimator assumes finite marginal mean and variance. It is
/// **not rank-normalized or folded R-hat** and can miss scale or tail differences.
/// A value near one is not proof of convergence, adequate length, or exploration
/// of all modes. Use longer runs, dispersed starts, ESS, and trace inspection.
/// [`RankNormalizedSplitRhat`] helps detect location disagreement with heavy
/// tails. Use [`CombinedRhat`] to include folding for scale sensitivity.
///
/// # Examples
///
/// Select the same named observable from each original [`crate::Trace`] chain,
/// then borrow the collected columns for estimation. The rows below are short
/// synthetic production records for demonstrating selection, not evidence of
/// adequate sampling. Real inputs must satisfy the comparability and warmup
/// requirements above; selection preserves insertion order and checks neither.
///
/// ```
/// use markov_chain_monte_carlo::prelude::{
///     ChainId, SplitRhat, Trace, TraceError, TraceRecord, TraceStepOutcome,
/// };
///
/// let chain_ids = [ChainId::new(10), ChainId::new(20)];
/// let mut trace = Trace::new(["energy"])?;
/// for (id, energies) in chain_ids.into_iter().zip([
///     [1.0, 2.0, 3.0, 4.0],
///     [3.0, 4.0, 5.0, 6.0],
/// ]) {
///     for (index, energy) in energies.into_iter().enumerate() {
///         trace.push(TraceRecord::new(
///             id, index + 1, TraceStepOutcome::accepted(), -energy, vec![energy],
///         ))?;
///     }
/// }
/// let columns: Result<Vec<Vec<f64>>, TraceError> = chain_ids.iter().map(|&id| {
///     trace.observable_values(id, "energy").map(|values| values.copied().collect())
/// }).collect();
/// let columns = columns?;
/// let chains: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
/// let result = SplitRhat::estimate(&chains);
/// assert!(matches!(result, Ok(rhat)
///     if rhat.chain_count() == 2 && (rhat.value() - (35.0_f64 / 6.0).sqrt()).abs() < 1e-14));
/// # Ok::<(), TraceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct SplitRhat {
    /// Positive finite result of the classical split variance ratio.
    estimate: f64,
    /// Number of original chains, before constructing twice as many halves.
    chain_count: usize,
    /// Original length, retained to report whether splitting omitted a draw.
    samples_per_chain: usize,
}

impl SplitRhat {
    /// Estimate classical split R-hat from borrowed, equally long scalar chains.
    ///
    /// Supply at least two original chains, each with at least four draws,
    /// using the observable and sampling prerequisites described on [`Self`].
    /// Each chain contributes its first and last `floor(N/2)` draws; an odd
    /// middle draw is omitted from moments but still checked for finiteness.
    /// These minimum counts make the formula defined, not statistically reliable.
    /// The returned summary is independent of the input buffers, which are unchanged.
    ///
    /// Time is `O(chains * samples)` and auxiliary memory is `O(1)`.
    /// Common shifted scaling and compensated sums avoid overflow; centering
    /// within each half preserves small local variation at large offsets.
    /// Extremely different scales can still underflow within-half variances.
    ///
    /// # Examples
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{SplitRhat, SplitRhatError};
    ///
    /// let left = [0.0, 2.0, 0.0, 2.0];
    /// let right = [2.0, 4.0, 2.0, 4.0];
    /// let rhat = SplitRhat::estimate(&[&left, &right])?;
    /// assert!((rhat.value() - (7.0_f64 / 6.0).sqrt()).abs() < 1e-14);
    /// assert_eq!(rhat.chain_count(), 2);
    /// assert_eq!(rhat.samples_per_split_chain(), 2);
    /// # Ok::<(), SplitRhatError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// - [`SplitRhatError::InsufficientChains`]: fewer than two original chains.
    /// - [`SplitRhatError::InsufficientSamples`]: a chain has fewer than four draws.
    /// - [`SplitRhatError::UnequalLengths`]: a chain differs in length from the first.
    /// - [`SplitRhatError::NonFiniteSample`]: any supplied draw is NaN or infinite,
    ///   including a middle draw omitted by splitting.
    /// - [`SplitRhatError::ConstantSplitChain`]: all draws in a half are exactly
    ///   equal as represented by `f64`, even if other halves vary.
    /// - [`SplitRhatError::UnresolvedVariance`]: a nonconstant half's computed
    ///   variance is nonpositive or nonfinite, including underflow after common
    ///   scaling. The error identifies the original chain and half.
    /// - [`SplitRhatError::NumericalFailure`]: the final estimate is nonpositive
    ///   or nonfinite after all individual halves passed their variance checks.
    ///
    /// Chain count is checked first. Then lengths are checked in input order,
    /// with minimum length before equality for each chain, followed by finiteness
    /// of every original sample. Moment calculation then checks each half for
    /// constancy and numerical failure. Chain indices in errors are input-slice
    /// positions; they do not identify [`crate::ChainId`] values.
    pub fn estimate(chains: &[&[f64]]) -> Result<Self, SplitRhatError> {
        let input = SplitRhatInput::parse(chains)?;
        Self::from_input(&input)
    }

    fn from_input(input: &SplitRhatInput<'_>) -> Result<Self, SplitRhatError> {
        let chains = input.chains;
        let sample_count = input.samples_per_chain;
        let half_length = sample_count / 2;
        let split = |index: usize| {
            let chain = input.chains[index];
            [&chain[..half_length], &chain[sample_count - half_length..]]
        };
        let halves = (0..chains.len()).flat_map(split);
        let origin = input.chains[0][0];
        // Use a common factor for every half; separate per-chain scaling would
        // erase between-chain differences and change the diagnostic.
        let (minimum, maximum) = halves
            .clone()
            .flatten()
            .fold((origin, origin), |(low, high), &value| {
                (low.min(value), high.max(value))
            });
        let halve = !(maximum - minimum).is_finite();
        let difference = |value: f64, anchor: f64| {
            if halve {
                anchor.mul_add(-0.5, value * 0.5)
            } else {
                value - anchor
            }
        };
        // Both forms of the anchored difference are monotone in the draw.
        let scale = difference(minimum, origin)
            .abs()
            .max(difference(maximum, origin).abs());
        if scale == 0.0 {
            return Err(SplitRhatError::ConstantSplitChain {
                chain_index: 0,
                half: 0,
            });
        }
        let n = count_as_f64(half_length);
        // Cache up to 64 split means on the stack. Recompute any remaining
        // means in the between-chain pass to preserve constant auxiliary space.
        let mut cached = [0.0; 64];
        let scaled = |x, anchor| difference(x, anchor) / scale;
        let mut means = CompensatedSum::default();
        let mut variances = CompensatedSum::default();
        // Advance independent Kahan sums together, but consume their results
        // in chain and half order so the first failing half is unchanged.
        let pairs = chains.len() / 2;
        let paired = (0..pairs).flat_map(|pair| {
            let [first_left, first_right] = split(pair * 2);
            let [second_left, second_right] = split(pair * 2 + 1);
            half_moments([first_left, first_right, second_left, second_right], scaled)
        });
        let last = (2 * pairs..chains.len()).flat_map(|i| half_moments(split(i), scaled));
        for (index, (half, (mean_delta, variance))) in
            halves.clone().zip(paired.chain(last)).enumerate()
        {
            let anchor = half[0];
            #[expect(
                clippy::float_cmp,
                reason = "constant means exactly equal represented observations, including signed zero"
            )]
            let constant = half.iter().all(|&value| value == anchor);
            if constant {
                return Err(SplitRhatError::ConstantSplitChain {
                    chain_index: index / 2,
                    half: index % 2,
                });
            }
            if !variance.is_finite() || variance <= 0.0 {
                return Err(SplitRhatError::UnresolvedVariance {
                    chain_index: index / 2,
                    half: index % 2,
                });
            }
            let mean = scaled(anchor, origin) + mean_delta;
            if let Some(slot) = cached.get_mut(index) {
                *slot = mean;
            }
            means.add(mean);
            variances.add(variance);
        }
        let m = 2.0 * count_as_f64(input.chains.len());
        let mean = means.total() / m;
        let between_over_n = compensated_sum(halves.enumerate().map(|(index, half)| {
            let half_mean = cached.get(index).copied().unwrap_or_else(|| {
                let anchor = half[0];
                scaled(anchor, origin)
                    + compensated_sum(half.iter().map(|&x| scaled(x, anchor))) / n
            });
            (half_mean - mean).powi(2)
        })) / (m - 1.0);
        let within = variances.total() / m;
        // Taking square roots before division avoids overflowing B/W when
        // R-hat itself is still representable.
        let estimate = ((n - 1.0) / n).mul_add(within, between_over_n).sqrt() / within.sqrt();
        if !estimate.is_finite() || estimate <= 0.0 {
            return Err(SplitRhatError::NumericalFailure);
        }
        Ok(Self {
            estimate,
            chain_count: input.chains.len(),
            samples_per_chain: sample_count,
        })
    }

    /// Estimated dimensionless classical split R-hat, without a floor at one.
    ///
    /// Always positive and finite after successful estimation. A value near
    /// one means the estimated variances agree; it does not prove convergence.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.estimate
    }

    /// Number of original chains, before splitting.
    #[must_use]
    pub const fn chain_count(self) -> usize {
        self.chain_count
    }

    /// Supplied sample count per original chain, including an omitted middle draw.
    #[must_use]
    pub const fn samples_per_chain(self) -> usize {
        self.samples_per_chain
    }

    /// Used sample count per split chain; half the original length, rounded down.
    #[must_use]
    pub const fn samples_per_split_chain(self) -> usize {
        self.samples_per_chain / 2
    }
}

/// Rank-normalized split R-hat component for one scalar observable.
///
/// Use [`Self::estimate`] with borrowed scalar chains, then read the component
/// with [`Self::value`] and inspect the original and retained sample counts.
///
/// This distinct type identifies the estimator; [`SplitRhat`] remains the
/// classical raw-moment estimator. Supply comparable post-warmup chains under
/// the sampling assumptions documented on [`SplitRhat`]. Callers own warmup,
/// recording cadence, chain independence, and any decision thresholds.
///
/// Split first, pool all retained draws, assign one-based average ranks to ties,
/// then transform each rank `r` to `Phi^-1((r - 3/8) / (S + 1/4))`, where `S`
/// counts retained draws across all chains. Apply the split variance ratio to
/// these normal scores, preserving chain and half identity. Signed zeros tie;
/// integer/count observations represented as `f64` need no jitter. Strictly
/// monotone transformations that preserve represented ties and ordering preserve
/// this diagnostic up to floating-point rounding, including order reversal.
/// Conversion to `f64` can merge distinct integers beyond `2^53`; preserve the
/// observable's relevant distinctions before supplying these scalar slices.
///
/// See Vehtari et al. (2021), [Sections 3.1 and 4.1, equation (14)](https://arxiv.org/html/1903.08008v5#S4.SS1).
/// Rank normalization avoids requiring finite marginal moments of the original
/// distribution, but every supplied draw must still be finite. This component
/// **omits folding and the combined maximum** from Section 4.2. It can miss
/// scale disagreement and does not certify convergence or adequate sampling.
/// Use [`CombinedRhat`] for both components, or [`FoldedRankNormalizedSplitRhat`]
/// to inspect the scale-sensitive component separately.
///
/// # Examples
///
/// These short synthetic count traces demonstrate estimation and count metadata,
/// not adequate sampling. Real post-warmup traces must satisfy the comparability
/// assumptions above. With five draws per chain, each middle draw is omitted
/// before ranking and each retained half contains two draws.
///
/// ```
/// use markov_chain_monte_carlo::prelude::{RankNormalizedSplitRhat, SplitRhatError};
///
/// let counts_a = [2.0, 4.0, 3.0, 4.0, 6.0];
/// let counts_b = [3.0, 5.0, 4.0, 5.0, 7.0];
/// let result = RankNormalizedSplitRhat::estimate(&[&counts_a, &counts_b])?;
/// println!("Rank-normalized split R-hat component: {}", result.value());
/// assert_eq!(result.chain_count(), 2);
/// assert_eq!(result.samples_per_chain(), 5);
/// assert_eq!(result.samples_per_split_chain(), 2);
/// # Ok::<(), SplitRhatError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct RankNormalizedSplitRhat {
    /// Variance ratio of normal scores, with original input counts restored.
    summary: SplitRhat,
}

impl RankNormalizedSplitRhat {
    /// Estimate the rank-normalized split component from borrowed scalar chains.
    ///
    /// Requires two or more equal-length original chains of at least four draws.
    /// Each contributes its first and last `floor(N/2)` draws, in that order;
    /// an odd middle draw is checked for finiteness but omitted before ranking.
    /// These minima define the formula, not its statistical reliability.
    /// Inputs remain unchanged and the result retains no borrow of them.
    /// Sorting costs `O(S log S)` time and `O(S)` auxiliary memory.
    ///
    /// Normal scores use Wichura's AS 241 inverse-normal approximation, with
    /// lower-tail evaluation and symmetry to avoid upper-tail cancellation.
    /// Independent fixtures check inverse-normal absolute error within `2e-14`
    /// and diagnostic relative error within `5e-13`; these are tested tolerances,
    /// not a correctly-rounded guarantee for every platform.
    ///
    /// # Errors
    ///
    /// Checks original chain count, lengths, then finiteness in the same order
    /// as [`SplitRhat::estimate`]. Next, [`SplitRhatError::TooManyRankedSamples`]
    /// rejects pooled retained counts above `2^50`, or unrepresentable pooled
    /// buffer layouts before allocation. Its fields preserve the chain count, retained half length,
    /// and effective limit even when the pooled count cannot fit in `usize`.
    ///
    /// Moment errors from [`SplitRhat::estimate`] retain the original chain and
    /// half indices. Each half is checked for constancy, then unresolved score
    /// variance, in original chain order. Any constant half is rejected, including
    /// when other halves vary; signed zeros compare equal. A varying half with
    /// unresolvable score variance yields [`SplitRhatError::UnresolvedVariance`].
    /// [`SplitRhatError::NumericalFailure`] applies only after all halves pass
    /// these checks and the final ratio is not positive and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{RankNormalizedSplitRhat, SplitRhatError};
    ///
    /// let a = [0.0, 1.0, 0.0, 1.0];
    /// let b = [2.0, 3.0, 2.0, 3.0];
    /// let result = RankNormalizedSplitRhat::estimate(&[&a, &b])?;
    /// assert!(result.value() > 1.0);
    /// assert_eq!(result.chain_count(), 2);
    /// assert_eq!(result.samples_per_chain(), 4);
    /// assert_eq!(result.samples_per_split_chain(), 2);
    /// # Ok::<(), SplitRhatError>(())
    /// ```
    pub fn estimate(chains: &[&[f64]]) -> Result<Self, SplitRhatError> {
        SplitRhatInput::parse(chains)?.ranked()?.rank_normalized()
    }

    /// Positive finite rank-normalized split component, without a floor at one.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.summary.value()
    }

    /// Number of original chains, before splitting.
    #[must_use]
    pub const fn chain_count(self) -> usize {
        self.summary.chain_count()
    }

    /// Original draws per chain, including any omitted middle draw.
    #[must_use]
    pub const fn samples_per_chain(self) -> usize {
        self.summary.samples_per_chain()
    }

    /// Retained draws per half; each original chain contributes two halves.
    #[must_use]
    pub const fn samples_per_split_chain(self) -> usize {
        self.summary.samples_per_split_chain()
    }
}

/// Folded rank-normalized split R-hat, sensitive to scale disagreement.
///
/// Use [`Self::estimate`] to compare ranked distances from the pooled median,
/// then inspect [`Self::value`] and the original and retained sample counts.
/// The summary owns its result and metadata and retains no input borrow.
/// This estimator requires no optional Cargo features.
///
/// Fold around the pooled median of **all original draws**, including odd middle
/// draws, then retain the first and last `floor(N/2)` draws per chain and rank
/// their absolute deviations. This matches `posterior` 1.7.0's fold-before-split
/// convention and first/last-half splitting. See
/// [Vehtari et al., Section 4.2](https://arxiv.org/html/1903.08008v5#S4.SS2).
/// Sampling prerequisites and rank/tie contracts are those of [`RankNormalizedSplitRhat`].
/// A small value alone is not evidence of mixing; use [`CombinedRhat`].
///
/// The median uses an overflow-safe midpoint. Deviations use ordinary `f64`
/// subtraction; when any deviation would overflow, all draws and the median
/// are first halved. This common factor preserves ranks, except for ordinary
/// rounding ties. Inexact halving is rejected rather than losing subnormal bits.
/// This is floating-point folding, not exact real arithmetic: nearby deviations
/// can round to ties. For `S` original draws across all chains, estimation takes
/// `O(S log S)` time and `O(S)` auxiliary space.
///
/// # Examples
///
/// These short synthetic traces illustrate the contract, not adequate sampling.
/// Their odd middle draws affect the median, but each retained half has two draws.
///
/// ```
/// use markov_chain_monte_carlo::prelude::{FoldedRankNormalizedSplitRhat, SplitRhatError};
///
/// let a = [-3.0, 0.0, 100.0, 1.0, 4.0];
/// let b = [-2.0, 1.0, 200.0, 3.0, 8.0];
/// let folded = FoldedRankNormalizedSplitRhat::estimate(&[&a, &b])?;
/// println!("Folded split R-hat: {}", folded.value());
/// assert_eq!(folded.chain_count(), 2);
/// assert_eq!(folded.samples_per_chain(), 5);
/// assert_eq!(folded.samples_per_split_chain(), 2);
/// # Ok::<(), SplitRhatError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct FoldedRankNormalizedSplitRhat {
    /// Ranked-deviation estimate with the original input counts preserved.
    summary: RankNormalizedSplitRhat,
}

impl FoldedRankNormalizedSplitRhat {
    /// Estimate the folded component without mutating the borrowed observations.
    ///
    /// Supply at least two comparable post-warmup chains of equal length, each
    /// with at least four finite draws, under the sampling assumptions on [`SplitRhat`].
    /// The minimum counts make the formula defined, not statistically reliable.
    /// Folding precedes splitting as described on [`Self`]; success retains no borrow.
    ///
    /// # Errors
    ///
    /// Input checks have the same precedence as [`RankNormalizedSplitRhat::estimate`]:
    ///
    /// - [`SplitRhatError::InsufficientChains`]: fewer than two original chains.
    /// - [`SplitRhatError::InsufficientSamples`]: fewer than four draws in a chain.
    /// - [`SplitRhatError::UnequalLengths`]: a chain differs in length from the first.
    /// - [`SplitRhatError::NonFiniteSample`]: any original draw is NaN or infinite.
    /// - [`SplitRhatError::TooManyRankedSamples`]: the retained rank count exceeds
    ///   `2^50`, or an original or retained buffer exceeds the platform limit.
    ///
    /// After these checks, [`SplitRhatError::UnresolvedFolding`] rejects inexact
    /// halving of any original draw or the median when avoiding deviation overflow.
    /// Moment errors identify the original chain and **folded** half:
    /// [`SplitRhatError::ConstantSplitChain`] rejects even one constant half;
    /// [`SplitRhatError::UnresolvedVariance`] reports a varying half whose normal-score
    /// variance is not positive and finite. [`SplitRhatError::NumericalFailure`]
    /// reports a nonpositive or nonfinite final ratio after all half checks pass.
    ///
    /// # Examples
    ///
    /// Balanced binary draws can vary in every half yet have constant absolute
    /// deviations. Use [`CombinedRhat`] to retain the location component as well.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{FoldedRankNormalizedSplitRhat, SplitRhatError};
    ///
    /// let a = [0.0, 1.0, 0.0, 1.0];
    /// let b = [1.0, 0.0, 1.0, 0.0];
    /// assert!(matches!(
    ///     FoldedRankNormalizedSplitRhat::estimate(&[&a, &b]),
    ///     Err(SplitRhatError::ConstantSplitChain { chain_index: 0, half: 0, .. })
    /// ));
    /// ```
    pub fn estimate(chains: &[&[f64]]) -> Result<Self, SplitRhatError> {
        SplitRhatInput::parse(chains)?.ranked()?.folded(None)
    }

    /// Positive finite dimensionless folded component, without clipping values below one.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.summary.value()
    }

    /// Original chain count, before splitting.
    #[must_use]
    pub const fn chain_count(self) -> usize {
        self.summary.chain_count()
    }

    /// Original draws per chain; all contribute to the folding median.
    #[must_use]
    pub const fn samples_per_chain(self) -> usize {
        self.summary.samples_per_chain()
    }

    /// Retained draws per half after folding.
    #[must_use]
    pub const fn samples_per_split_chain(self) -> usize {
        self.summary.samples_per_split_chain()
    }
}

/// Both rank-based split R-hat components and their available combined maximum.
///
/// Use [`Self::estimate`] with comparable post-warmup chains under the sampling
/// assumptions on [`SplitRhat`]. [`Self::rank_normalized`] exposes the location
/// component, and [`Self::folded`] exposes the scale-sensitive component.
/// The report owns its results and metadata without retaining an input borrow.
/// No optional Cargo features are required. For `S` original draws across all
/// chains, estimation takes `O(S log S)` time and `O(S)` auxiliary space.
///
/// Input errors are returned by [`Self::estimate`]. Valid inputs produce a report
/// retaining each component's typed success or failure and original sample counts.
/// [`Self::value`] is `None` if **either** component is unavailable; it never
/// substitutes the other component or a passing sentinel. A constant observable
/// may be structurally expected, but excluding it from a gate is caller policy,
/// not evidence of mixing. A finite result is also not a convergence certificate.
/// Warmup, cadence, chain independence, and thresholds remain caller responsibilities.
/// Mean ESS is unchanged and is not bulk or tail ESS.
///
/// # Examples
///
/// These synthetic equal-location, different-scale traces show why both components
/// matter: the location component misses the scale disagreement. Their short
/// lengths demonstrate the API, not a recommended sample size or decision threshold.
///
/// ```
/// use markov_chain_monte_carlo::prelude::{CombinedRhat, SplitRhatError};
/// let a = [-1.0, 1.0, -2.0, 2.0, -1.0, 1.0, -2.0, 2.0];
/// let b = [-10.0, 10.0, -20.0, 20.0, -10.0, 10.0, -20.0, 20.0];
/// let report = CombinedRhat::estimate(&[&a, &b])?;
/// assert!(report.rank_normalized()?.value() < 1.0);
/// assert!(report.folded()?.value() > 1.9);
/// assert_eq!(report.value(), Some(report.folded()?.value()));
/// # Ok::<(), SplitRhatError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct CombinedRhat {
    /// Location component or its failure, computed independently of folding.
    rank_normalized: Result<RankNormalizedSplitRhat, SplitRhatError>,
    /// Scale component or its failure; never replaced by the location component.
    folded: Result<FoldedRankNormalizedSplitRhat, SplitRhatError>,
    /// Original chain count, available even when either component fails.
    chain_count: usize,
    /// Original length, including any middle draw used only by the folding median.
    samples_per_chain: usize,
}

impl CombinedRhat {
    /// Compute both components, preserving failures independently.
    ///
    /// Supply at least two equally long chains, each with at least four finite
    /// draws. The location component ranks first/last halves; the folded component
    /// uses the pooled median of all original draws before the same splitting.
    /// Inputs remain unchanged. Count minima and sampling prerequisites are those
    /// of [`SplitRhat`]; scalar slices cannot establish chain independence or mixing.
    ///
    /// # Errors
    ///
    /// Returns [`SplitRhatError::InsufficientChains`] for fewer than two chains,
    /// [`SplitRhatError::InsufficientSamples`] for a chain shorter than four draws,
    /// [`SplitRhatError::UnequalLengths`] for unequal lengths, or
    /// [`SplitRhatError::NonFiniteSample`] for any NaN or infinite original draw.
    /// [`SplitRhatError::TooManyRankedSamples`] rejects retained counts above `2^50`
    /// or original or retained buffers exceeding the platform limit.
    /// Checks follow the order documented on [`RankNormalizedSplitRhat::estimate`].
    ///
    /// Valid inputs produce `Ok(report)` even when a component is unavailable.
    /// Inspect [`Self::rank_normalized`] and [`Self::folded`] for their stored
    /// constancy, variance, arithmetic, or final-ratio errors; these are not returned
    /// directly by this method. [`Self::value`] is `None` if either component failed.
    ///
    /// # Examples
    ///
    /// Distinguish invalid inputs from a valid observable with unavailable folding:
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{CombinedRhat, SplitRhatError};
    ///
    /// let a = [0.0, 1.0, 0.0, 1.0];
    /// let b = [1.0, 0.0, 1.0, 0.0];
    /// assert!(matches!(
    ///     CombinedRhat::estimate(&[&a]),
    ///     Err(SplitRhatError::InsufficientChains { count: 1, .. })
    /// ));
    /// let report = CombinedRhat::estimate(&[&a, &b])?;
    /// println!("Available location component: {}", report.rank_normalized()?.value());
    /// assert!(matches!(report.folded(), Err(SplitRhatError::ConstantSplitChain { .. })));
    /// assert_eq!(report.value(), None);
    /// assert_eq!(report.samples_per_chain(), 4);
    /// # Ok::<(), SplitRhatError>(())
    /// ```
    pub fn estimate(chains: &[&[f64]]) -> Result<Self, SplitRhatError> {
        let input = SplitRhatInput::parse(chains)?.ranked()?;
        let ordered = input.ordered_retained(std::convert::identity);
        let rank_normalized = input.summarize(&input.scores(&ordered));
        Ok(Self {
            rank_normalized,
            folded: input.folded(Some(ordered)),
            chain_count: chains.len(),
            samples_per_chain: input.input.samples_per_chain,
        })
    }

    /// Build both components from the original indexed order and return
    /// the retained normal scores in chain order for bulk ESS.
    pub(super) fn with_scores(
        input: &RankedRhatInput<'_>,
        originals: &[(usize, f64)],
    ) -> (Self, Vec<f64>) {
        let mut ordered = originals.to_vec();
        let n = input.samples_per_chain();
        if !n.is_multiple_of(2) {
            // Omit each middle observation before ranking, then map its
            // neighbors to the compact split-chain storage used by ESS.
            ordered.retain_mut(|(index, _)| {
                let offset = *index % n;
                let chain = *index / n;
                if offset == n / 2 {
                    return false;
                }
                *index -= chain + usize::from(offset > n / 2);
                true
            });
        }
        let scores = input.scores(&ordered);
        let mid = originals.len() / 2;
        let median = if originals.len().is_multiple_of(2) {
            originals[mid - 1].1.midpoint(originals[mid].1)
        } else {
            originals[mid].1
        };
        let report = Self {
            rank_normalized: input.summarize(&scores),
            folded: input.folded_at(median, Some(ordered)),
            chain_count: input.chains().len(),
            samples_per_chain: n,
        };
        (report, scores)
    }

    /// Maximum of both successful components; `None` if either is unavailable.
    ///
    /// A present value is positive, finite, and dimensionless; values below one
    /// are retained. Inspect [`Self::rank_normalized`] and [`Self::folded`] for
    /// the reason a value is unavailable. This reads stored results in `O(1)`
    /// time without recomputing either component or allocating.
    #[must_use]
    pub fn value(self) -> Option<f64> {
        Some(
            self.rank_normalized
                .ok()?
                .value()
                .max(self.folded.ok()?.value()),
        )
    }

    /// Rank-normalized location component, or its typed failure.
    ///
    /// # Errors
    ///
    /// Returns [`SplitRhatError::ConstantSplitChain`] for a constant retained half,
    /// [`SplitRhatError::UnresolvedVariance`] for a varying half whose normal-score
    /// variance is not positive and finite, or [`SplitRhatError::NumericalFailure`]
    /// for a nonpositive or nonfinite final ratio. Shape, finiteness, and count
    /// errors were already excluded by [`Self::estimate`]. No estimation is repeated.
    pub const fn rank_normalized(self) -> Result<RankNormalizedSplitRhat, SplitRhatError> {
        self.rank_normalized
    }

    /// Folded scale-sensitive component, or its typed failure.
    ///
    /// # Errors
    ///
    /// Returns [`SplitRhatError::UnresolvedFolding`] when overflow avoidance would
    /// lose subnormal precision, [`SplitRhatError::ConstantSplitChain`] for a constant
    /// folded half, [`SplitRhatError::UnresolvedVariance`] for unresolved normal-score
    /// variance in a varying folded half, or [`SplitRhatError::NumericalFailure`]
    /// for a nonpositive or nonfinite final ratio. See
    /// [`FoldedRankNormalizedSplitRhat::estimate`] for details. The stored failure
    /// remains available even if the location component succeeds; no estimation is repeated.
    pub const fn folded(self) -> Result<FoldedRankNormalizedSplitRhat, SplitRhatError> {
        self.folded
    }

    /// Original chain count, including when components are unavailable.
    #[must_use]
    pub const fn chain_count(self) -> usize {
        self.chain_count
    }

    /// Original draws per chain, including any odd middle draw.
    #[must_use]
    pub const fn samples_per_chain(self) -> usize {
        self.samples_per_chain
    }

    /// Retained draws per split half.
    #[must_use]
    pub const fn samples_per_split_chain(self) -> usize {
        self.samples_per_chain / 2
    }
}

/// Borrowed chains with the shape and finite-input preconditions for R-hat moments.
///
/// Checking two or more chains and equal lengths of at least four makes the
/// estimator's indexing, half slicing, and `n - 1`/`m - 1` denominators valid.
/// The shared borrow preserves these facts throughout estimation. It does not
/// establish independence, stationarity, or a common target. Constant halves
/// and numerical failures are classified later during moment calculation.
#[derive(Debug)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "keep accepted-input proofs internal to sibling diagnostic modules"
)]
pub(super) struct SplitRhatInput<'a> {
    chains: &'a [&'a [f64]],
    samples_per_chain: usize,
}

/// Finite, equally shaped chains whose pooled counts support rank allocation.
///
/// Construction preserves the input borrow and checks both original storage and
/// retained rank precision before ranking or folding can allocate.
#[derive(Debug)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "keep accepted-input proofs internal to sibling diagnostic modules"
)]
pub(super) struct RankedRhatInput<'a> {
    input: SplitRhatInput<'a>,
    retained_count: usize,
}

impl RankedRhatInput<'_> {
    /// Borrow the accepted original chains without exposing mutable proof state.
    pub(super) const fn chains(&self) -> &[&[f64]] {
        self.input.chains
    }

    /// Equal original length established by the shared parser.
    pub(super) const fn samples_per_chain(&self) -> usize {
        self.input.samples_per_chain
    }

    /// Retained split count checked for storage and exact rank arithmetic.
    pub(super) const fn retained_count(&self) -> usize {
        self.retained_count
    }

    /// Plot ranks need an index and exact ranks for every original draw.
    pub(super) fn ordered_originals(&self) -> Result<Vec<(usize, f64)>, SplitRhatError> {
        let count = self.samples_per_chain() * self.chains().len();
        if count > max_ranked_samples() {
            return Err(SplitRhatError::TooManyRankedSamples {
                chain_count: self.chains().len(),
                samples_per_split_chain: self.samples_per_chain() / 2,
                max_retained_samples: max_ranked_samples(),
            });
        }
        let mut sorted = Vec::with_capacity(count);
        sorted.extend(
            self.chains()
                .iter()
                .flat_map(|chain| chain.iter().copied())
                .enumerate(),
        );
        // Preserve signed-zero order for MCSE endpoints. Rank grouping
        // still treats the two zeros as ties after sorting.
        sorted.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        Ok(sorted)
    }

    pub(super) fn classical(&self) -> Result<SplitRhat, SplitRhatError> {
        SplitRhat::from_input(&self.input)
    }

    /// Unsplit order statistics include any middle draws omitted by splitting.
    pub(super) fn original_draws(&self) -> Vec<f64> {
        let mut values = Vec::with_capacity(self.samples_per_chain() * self.chains().len());
        for chain in self.chains() {
            values.extend_from_slice(chain);
        }
        values
    }

    /// Estimate from accepted input without reparsing the original observations.
    fn rank_normalized(&self) -> Result<RankNormalizedSplitRhat, SplitRhatError> {
        self.summarize(&self.normal_scores())
    }

    fn summarize(&self, scores: &[f64]) -> Result<RankNormalizedSplitRhat, SplitRhatError> {
        let retained_per_chain = 2 * (self.input.samples_per_chain / 2);
        let ranked_chains: Vec<_> = scores.chunks_exact(retained_per_chain).collect();
        let mut summary = SplitRhat::estimate(&ranked_chains)?;
        summary.samples_per_chain = self.input.samples_per_chain;
        Ok(RankNormalizedSplitRhat { summary })
    }

    /// Fold before splitting so odd middle draws still inform the median.
    ///
    /// The input type guarantees a nonempty finite pool with checked storage counts.
    /// One common halving factor avoids deviation overflow without erasing
    /// between-chain scale differences;
    /// the round-trip checks reject lost subnormal bits before ranking can hide them.
    /// Reusing rank normalization preserves its tie rules, original half indices,
    /// and unavailable-variance policy for the folded component.
    fn folded(
        &self,
        ordered: Option<Vec<(usize, f64)>>,
    ) -> Result<FoldedRankNormalizedSplitRhat, SplitRhatError> {
        let count = self.input.samples_per_chain * self.input.chains.len();
        let median = if let Some(sorted) = &ordered
            && count == self.retained_count
        {
            sorted[count / 2 - 1].1.midpoint(sorted[count / 2].1)
        } else {
            let mut pooled = self.original_draws();
            let mid = count / 2;
            if count.is_multiple_of(2) {
                let (a, b) = adjacent_order_statistics(&mut pooled, mid - 1);
                a.midpoint(b)
            } else {
                *pooled.select_nth_unstable_by(mid, f64::total_cmp).1
            }
        };
        self.folded_at(median, ordered)
    }

    #[expect(
        clippy::float_cmp,
        reason = "detect exact loss of subnormal bits during halving"
    )]
    fn folded_at(
        &self,
        median: f64,
        ordered: Option<Vec<(usize, f64)>>,
    ) -> Result<FoldedRankNormalizedSplitRhat, SplitRhatError> {
        let draws = self
            .input
            .chains
            .iter()
            .flat_map(|chain| chain.iter().copied());
        let halve = draws.clone().any(|x| !(x - median).is_finite());
        if halve
            && (median * 0.5 * 2.0 != median
                || draws.clone().any(|value| value * 0.5 * 2.0 != value))
        {
            return Err(SplitRhatError::UnresolvedFolding);
        }
        let fold = |value: f64| {
            if halve {
                value.mul_add(0.5, -(median * 0.5)).abs()
            } else {
                (value - median).abs()
            }
        };
        let folded = ordered.map_or_else(
            || self.ordered_retained(fold),
            |mut sorted| {
                // Absolute deviations decrease up to the median and increase
                // after it. Reverse the lower run so the adaptive stable sort
                // can merge the two runs, retaining indices for reconstruction.
                let mid = sorted.partition_point(|&(_, x)| x < median);
                for (_, x) in &mut sorted {
                    *x = fold(*x);
                }
                sorted[..mid].reverse();
                sorted.sort_by(|(_, a), (_, b)| a.total_cmp(b));
                sorted
            },
        );
        Ok(FoldedRankNormalizedSplitRhat {
            summary: self.summarize(&self.scores(&folded))?,
        })
    }

    /// Rank only retained draws, then scatter scores back into original
    /// chain/first-half/last-half order. No raw-value arithmetic is needed.
    pub(super) fn normal_scores(&self) -> Vec<f64> {
        self.scores(&self.ordered_retained(std::convert::identity))
    }

    fn ordered_retained(&self, transform: impl Fn(f64) -> f64) -> Vec<(usize, f64)> {
        let half_length = self.input.samples_per_chain / 2;
        let count = self.retained_count;
        sorted_draws(
            self.input
                .chains
                .iter()
                .flat_map(|chain| {
                    chain[..half_length]
                        .iter()
                        .chain(&chain[self.input.samples_per_chain - half_length..])
                })
                .copied()
                .map(transform),
            count,
        )
    }

    fn scores(&self, ordered: &[(usize, f64)]) -> Vec<f64> {
        let count = self.retained_count;
        let total = count_as_f64(count);
        // The retained count is even. Without ties, the ranks i+1 and
        // count-i have identical reflected numerators i+5/8, exact under
        // the rank bound. One lower-tail evaluation therefore serves both.
        #[expect(clippy::float_cmp, reason = "exact ties include signed zero")]
        if ordered.array_windows().all(|[a, b]| a.1 != b.1) {
            let mut scores = vec![0.0; count];
            let (lower, upper) = ordered.split_at(count / 2);
            for (i, (a, b)) in lower.iter().zip(upper.iter().rev()).enumerate() {
                let score = inverse_normal_lower_tail((count_as_f64(i) + 0.625) / (total + 0.25));
                scores[a.0] = score;
                scores[b.0] = -score;
            }
            return scores;
        }
        rank_transform(ordered, |rank| {
            let lower = rank - 0.375;
            let upper = total - rank + 0.625;
            let score = inverse_normal_lower_tail(lower.min(upper) / (total + 0.25));
            if lower <= upper { score } else { -score }
        })
    }
}

impl<'a> SplitRhatInput<'a> {
    /// Preserve pooled rank storage and precision evidence before any allocation.
    ///
    /// Accept the input only if ranks and their fractional offsets fit
    /// the `2^50` precision bound and both original and retained pooled buffers
    /// fit the platform allocation limit. The original-count guard also protects the folding median's
    /// unsplit pool. This shared check keeps standalone components and combined
    /// reports consistent about count failures before component estimation begins.
    pub(super) fn ranked(self) -> Result<RankedRhatInput<'a>, SplitRhatError> {
        let half_length = self.samples_per_chain / 2;
        let max_retained_samples = max_ranked_samples();
        let retained_count = self
            .chains
            .len()
            .checked_mul(2 * half_length)
            .filter(|&count| count <= max_retained_samples)
            .filter(|_| {
                self.chains
                    .len()
                    .checked_mul(self.samples_per_chain)
                    .is_some_and(|count| std::alloc::Layout::array::<f64>(count).is_ok())
            })
            .ok_or(SplitRhatError::TooManyRankedSamples {
                chain_count: self.chains.len(),
                samples_per_split_chain: half_length,
                max_retained_samples,
            })?;
        Ok(RankedRhatInput {
            input: self,
            retained_count,
        })
    }

    /// Check lengths before values, with shortness before unequal length within
    /// each original chain. Check all samples, including omitted middle draws.
    pub(super) fn parse(chains: &'a [&'a [f64]]) -> Result<Self, SplitRhatError> {
        if chains.len() < 2 {
            return Err(SplitRhatError::InsufficientChains {
                count: chains.len(),
            });
        }
        for (chain_index, chain) in chains.iter().enumerate() {
            if chain.len() < 4 {
                return Err(SplitRhatError::InsufficientSamples {
                    chain_index,
                    count: chain.len(),
                });
            }
            if chain.len() != chains[0].len() {
                return Err(SplitRhatError::UnequalLengths {
                    chain_index,
                    expected: chains[0].len(),
                    actual: chain.len(),
                });
            }
        }
        for (chain_index, chain) in chains.iter().enumerate() {
            if let Some(sample_index) = chain.iter().position(|value| !value.is_finite()) {
                return Err(SplitRhatError::NonFiniteSample {
                    chain_index,
                    sample_index,
                });
            }
        }
        Ok(Self {
            chains,
            samples_per_chain: chains[0].len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::{SplitRhatError, SplitRhatInput};
    use crate::numerics::{count_as_f64, inverse_normal_lower_tail};

    #[test]
    fn reflected_scores_match_individual_tail_evaluations_bit_for_bit() {
        // Interleaved ranks exercise both tails, the central region and scatter
        // back to chain order. The scalar formula evaluates each rank separately.
        let even: Vec<_> = (0..512).step_by(2).map(f64::from).collect();
        let odd: Vec<_> = (1..512).step_by(2).map(f64::from).collect();
        let chains = [even.as_slice(), odd.as_slice()];
        let scores = SplitRhatInput::parse(&chains)
            .unwrap()
            .ranked()
            .unwrap()
            .normal_scores();
        let total = count_as_f64(scores.len());
        assert_eq!(scores.len(), 512);
        for (value, score) in even.iter().chain(&odd).zip(scores) {
            let rank = value + 1.0;
            let lower = rank - 0.375;
            let upper = total - rank + 0.625;
            let tail = inverse_normal_lower_tail(lower.min(upper) / (total + 0.25));
            let expected = if lower <= upper { tail } else { -tail };
            assert_eq!(score.to_bits(), expected.to_bits(), "rank {rank}");
        }
    }

    #[test]
    fn rank_count_overflow_precedes_sample_access() {
        // Synthetic private count metadata exercises an otherwise infeasible
        // allocation boundary. Empty backing slices deliberately fail if the
        // guard starts reading samples before rejecting the count.
        let chains: [&[f64]; 2] = [&[], &[]];
        let input = SplitRhatInput {
            chains: &chains,
            samples_per_chain: usize::MAX,
        };
        let error = input.ranked().unwrap_err();
        let SplitRhatError::TooManyRankedSamples {
            chain_count,
            samples_per_split_chain,
            max_retained_samples,
        } = error
        else {
            panic!("expected a rank-count error, got {error:?}");
        };
        assert_eq!(chain_count, 2);
        assert_eq!(samples_per_split_chain, usize::MAX / 2);
        assert_eq!(
            max_retained_samples as u128,
            (isize::MAX as u128 / size_of::<(usize, f64)>() as u128).min(1_u128 << 50)
        );
        let message = error.to_string();
        for detail in [
            "pooling 2 chains".to_owned(),
            format!("{} samples per half", usize::MAX / 2),
            format!("{max_retained_samples} retained draws"),
            "overflows an original or retained pooled sample count".to_owned(),
        ] {
            assert!(message.contains(&detail), "missing {detail:?}: {message}");
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rank_count_limit_precedes_sample_access() {
        // Pooling 2 * (2^49 + 2) retained draws fits usize but exceeds 2^50.
        // As above, exercise only the count preflight with synthetic metadata.
        // On 32-bit targets the precision bound is above usize::MAX.
        let chains: [&[f64]; 2] = [&[], &[]];
        let input = SplitRhatInput {
            chains: &chains,
            samples_per_chain: (1_usize << 49) + 2,
        };
        assert_eq!(
            input.ranked().unwrap_err(),
            SplitRhatError::TooManyRankedSamples {
                chain_count: 2,
                samples_per_split_chain: (1_usize << 48) + 1,
                max_retained_samples: 1_usize << 50,
            }
        );
    }

    #[test]
    fn pooled_average_ranks_restore_original_chain_and_half_order() {
        let a = [3.0, 2.0, f64::MAX, 1.0, 2.0];
        let b = [4.0, -0.0, -f64::MAX, 0.0, 2.0];
        let chains = [&a[..], &b[..]];
        let scores = SplitRhatInput::parse(&chains)
            .unwrap()
            .ranked()
            .unwrap()
            .normal_scores();
        // Retained draws: [3,2,1,2,4,-0,+0,2]. Average pooled ranks:
        // [7,5,3,5,8,1.5,1.5,5]. In particular, signed zeros tie across halves.
        // scipy.special.ndtri((rank - 0.375) / 8.25), SciPy 1.16.2.
        let expected = [
            0.852_495_034_274_693_9,
            0.152_505_974_246_244_24,
            -0.472_789_120_992_267_4,
            0.152_505_974_246_244_24,
            1.434_200_159_686_379_4,
            -1.096_803_562_093_512_8,
            -1.096_803_562_093_512_8,
            0.152_505_974_246_244_24,
        ];
        assert_eq!(scores.len(), expected.len());
        for (score, reference) in scores.iter().zip(expected) {
            assert_abs_diff_eq!(*score, reference, epsilon = 2e-14);
        }
        assert_eq!(scores[5].to_bits(), scores[6].to_bits());
        assert_eq!(scores[1].to_bits(), scores[3].to_bits());
        assert_eq!(scores[1].to_bits(), scores[7].to_bits());
    }
}

//! Autocorrelation diagnostics for finite, regularly sampled scalar traces.

use std::{error::Error, fmt, time::Duration};

use crate::numerics::{LAG_BATCH, compensated_sum, count_as_f64, lag_covariances};

/// Failure to compute ESS per second because the measured duration is zero.
///
/// Returned by [`IntegratedAutocorrelationTime::effective_sample_size_per_second`].
/// Keep a rate unavailable when timing is absent or too short for the clock to
/// resolve; substituting a positive duration would invent a throughput estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EssRateError;

impl fmt::Display for EssRateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ESS per second requires a nonzero elapsed duration")
    }
}

impl Error for EssRateError {}

/// Errors from scalar autocorrelation diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AutocorrelationError {
    /// At least two samples are needed to estimate a variance.
    #[non_exhaustive]
    InsufficientSamples {
        /// Number of supplied samples.
        count: usize,
    },
    /// The requested inclusive maximum lag is not smaller than the sample count.
    #[non_exhaustive]
    InvalidMaxLag {
        /// Requested inclusive maximum lag.
        max_lag: usize,
        /// Number of supplied samples.
        sample_count: usize,
    },
    /// A sample is NaN or infinite.
    #[non_exhaustive]
    NonFiniteSample {
        /// Zero-based index in the supplied slice.
        index: usize,
    },
    /// All samples are equal, so normalized autocorrelation is undefined.
    ConstantTrace,
    /// No nonpositive pair was found within the available complete lag pairs.
    ///
    /// Increase the maximum lag or collect a longer trace. This error never
    /// substitutes a sum truncated only by the caller's lag limit.
    #[non_exhaustive]
    TruncationNotFound {
        /// Largest available lag, including any unpaired final lag.
        max_lag: usize,
    },
    /// The estimated integrated time is zero or negative.
    ///
    /// This can occur for short or strongly anticorrelated traces. No floor
    /// or absolute-value correction is applied.
    NonPositiveTime,
}

impl fmt::Display for AutocorrelationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientSamples { count } => {
                write!(f, "autocorrelation needs at least two samples, got {count}")
            }
            Self::InvalidMaxLag {
                max_lag,
                sample_count,
            } => {
                write!(
                    f,
                    "maximum lag {max_lag} must be less than sample count {sample_count}"
                )
            }
            Self::NonFiniteSample { index } => write!(f, "sample at index {index} is not finite"),
            Self::ConstantTrace => write!(f, "autocorrelation is undefined for a constant trace"),
            Self::TruncationNotFound { max_lag } => {
                write!(
                    f,
                    "no autocorrelation truncation pair found through lag {max_lag}"
                )
            }
            Self::NonPositiveTime => write!(
                f,
                "estimated integrated autocorrelation time is not positive"
            ),
        }
    }
}

impl Error for AutocorrelationError {}

/// Estimated autocorrelation function (ACF) of one scalar observable.
///
/// Use [`Self::estimate`] for an in-memory observable slice or a numeric column
/// loaded from CSV. Analyze each chain separately, in time order, after burn-in,
/// with a fixed interval between samples. Keep rejected steps and no-proposal
/// self-loops: dropping repeated states changes the sampled process. These
/// temporal assumptions cannot be checked from a scalar slice.
///
/// The result owns its computed estimates independently of the input samples.
/// The input buffer can be changed or dropped after estimation; [`Self::values`]
/// borrows the estimates from this result.
///
/// The estimator uses the sample mean and the **biased** autocovariance:
/// `rho[k] = sum((x[i] - mean) * (x[i+k] - mean)) / sum((x[i] - mean)^2)`.
/// Both sums use the same implicit divisor `N`, not `N-k`. Lag zero is exactly
/// one. Large-lag estimates are noisy; summing every lag is not a useful
/// integrated-time estimate.
///
/// # Examples
///
/// Select one observable by name with [`crate::Trace::observable_values`],
/// retaining every production row for one chain. This example's rows are
/// inserted in time order at a fixed recording interval. The short synthetic
/// trace demonstrates the workflow, not adequate length or convergence.
///
/// ```
/// use markov_chain_monte_carlo::prelude::{
///     Autocorrelation, ChainId, Trace, TraceError, TraceRecord, TraceStepOutcome,
/// };
///
/// let chain_id = ChainId::new(0);
/// let mut trace = Trace::new(["energy"])?;
/// for (index, energy) in [1.0, 2.0, 3.0, 4.0].into_iter().enumerate() {
///     trace.push(TraceRecord::new(
///         chain_id, index + 1, TraceStepOutcome::accepted(), -energy, vec![energy],
///     ))?;
/// }
/// let energy: Vec<_> = trace.observable_values(chain_id, "energy")?.copied().collect();
/// let max_lag = energy.len().saturating_sub(1).min(1_000);
/// let result = Autocorrelation::estimate(&energy, max_lag)
///     .and_then(|acf| acf.integrated_time());
/// assert!(matches!(result, Ok(time)
///     if (time.estimate() - 1.5).abs() < 1e-14
///         && time.window() == 1
///         && time.sample_count() == 4), "{result:?}");
/// # Ok::<(), TraceError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct Autocorrelation {
    values: Vec<f64>,
    sample_count: usize,
}

impl Autocorrelation {
    /// Estimate lags `0..=max_lag` by direct summation.
    ///
    /// Cost is `O(N * (max_lag + 1))` time and `O(N + max_lag)` memory. No FFT
    /// dependency is required. Choose a bounded lag budget for long traces.
    /// Shifted, scaled centering avoids overflow and preserves small variations
    /// around large offsets; compensated sums reduce accumulation error.
    /// Rounding and loss of tiny contributions at extreme mixed scales remain.
    ///
    /// # Examples
    ///
    /// ```
    /// use markov_chain_monte_carlo::{Autocorrelation, AutocorrelationError};
    ///
    /// let acf = {
    ///     let samples = vec![1.0, 2.0, 3.0, 4.0];
    ///     Autocorrelation::estimate(&samples, 3)?
    /// }; // The sample buffer has been dropped; the estimates remain available.
    /// assert_eq!(acf.sample_count(), 4);
    /// assert_eq!(acf.values()[0], 1.0);
    /// assert!((acf.values()[1] - 0.25).abs() < 1e-14);
    /// # Ok::<(), AutocorrelationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`AutocorrelationError::InsufficientSamples`] for fewer than two
    /// samples, [`AutocorrelationError::InvalidMaxLag`] for `max_lag >= N`,
    /// [`AutocorrelationError::NonFiniteSample`] for NaN or infinity, or
    /// [`AutocorrelationError::ConstantTrace`] for zero variance, in that order.
    pub fn estimate(samples: &[f64], max_lag: usize) -> Result<Self, AutocorrelationError> {
        let sample_count = samples.len();
        if sample_count < 2 {
            return Err(AutocorrelationError::InsufficientSamples {
                count: sample_count,
            });
        }
        if max_lag >= sample_count {
            return Err(AutocorrelationError::InvalidMaxLag {
                max_lag,
                sample_count,
            });
        }
        if let Some(index) = samples.iter().position(|value| !value.is_finite()) {
            return Err(AutocorrelationError::NonFiniteSample { index });
        }
        let origin = samples[0];
        if max_lag == 0 {
            // Lag zero is defined exactly once the trace has variation.
            #[expect(clippy::float_cmp, reason = "test for exact represented constancy")]
            if samples.iter().all(|&value| value == origin) {
                return Err(AutocorrelationError::ConstantTrace);
            }
            return Ok(Self {
                values: vec![1.0],
                sample_count,
            });
        }
        let mut centered: Vec<_> = samples.iter().map(|value| value - origin).collect();
        // Finite inputs can yield infinite differences, but never NaNs.
        // The scale doubles as the overflow check.
        let max_abs = |values: &[f64]| values.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let mut scale = max_abs(&centered);
        if !scale.is_finite() {
            // Opposite-sign extreme values can overflow subtraction. Halving
            // before subtracting is safe here; subsequent scaling cancels it.
            for (delta, value) in centered.iter_mut().zip(samples) {
                *delta = origin.mul_add(-0.5, value * 0.5);
            }
            scale = max_abs(&centered);
        }
        if scale == 0.0 {
            return Err(AutocorrelationError::ConstantTrace);
        }
        for value in &mut centered {
            *value /= scale;
        }
        let mean = compensated_sum(centered.iter().copied()) / count_as_f64(sample_count);
        for value in &mut centered {
            *value -= mean;
        }
        // Lag zero is the variance sum. Process it alongside the other lags.
        let count = max_lag + 1;
        let mut values = Vec::with_capacity(count);
        for lag in (0..count).step_by(LAG_BATCH) {
            let remaining = count - lag;
            if remaining <= 4 {
                values.extend_from_slice(&lag_covariances::<4>(&centered, lag)[..remaining]);
            } else {
                let sums = lag_covariances::<LAG_BATCH>(&centered, lag);
                values.extend_from_slice(&sums[..remaining.min(LAG_BATCH)]);
            }
        }
        let variance_sum = values[0];
        values[0] = 1.0;
        for value in &mut values[1..] {
            *value /= variance_sum;
        }
        Ok(Self {
            values,
            sample_count,
        })
    }

    /// Borrow the ACF, indexed by lag, including lag zero.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Number of input samples, including repeated states.
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// Estimate integrated autocorrelation time using Geyer's initial monotone sequence.
    ///
    /// Form pairs `P[j] = rho[2*j] + rho[2*j+1]`, starting at lag zero. Stop
    /// **before** the first nonpositive pair, then replace each retained pair
    /// with the minimum of itself and all earlier pairs. Return
    /// `tau = -1 + 2 * sum(P)`. An unpaired final lag is ignored. The ACF itself
    /// is unchanged. See [Geyer's method and assumptions](https://www.stat.umn.edu/geyer/mcmc/library/mcmc/html/initseq.html).
    ///
    /// This uses the convention `tau = 1 + 2 * sum(rho[k], k >= 1)`, in
    /// **recorded-sample intervals**, for which independent samples have true
    /// `tau = 1`. Positive estimates below one are retained for anticorrelation.
    /// Multiply by the recording interval to express time in transition steps.
    /// For thinned traces, this only changes the units of the retained-series
    /// estimate; it does not reconstruct the unthinned chain's integrated time.
    ///
    /// The sequence justification assumes a stationary, reversible chain with
    /// finite variance and summable autocorrelations. A finite estimate does not
    /// establish stationarity, convergence, or adequate length. Compare results
    /// across longer runs and lag budgets; short traces can severely underestimate
    /// slow modes even when a truncation pair is found.
    /// Pair signs and the final positivity check use rounded `f64` estimates;
    /// results near zero can be sensitive to roundoff or underflow.
    ///
    /// # Examples
    ///
    /// For integrated time alone, chain the two fallible stages:
    ///
    /// ```
    /// use markov_chain_monte_carlo::{Autocorrelation, AutocorrelationError};
    ///
    /// let time = Autocorrelation::estimate(&[1.0, 2.0, 3.0, 4.0], 3)?.integrated_time()?;
    /// assert!((time.estimate() - 1.5).abs() < 1e-14);
    /// assert_eq!(time.window(), 1);
    /// // This four-sample arithmetic example is not evidence of convergence.
    /// # Ok::<(), AutocorrelationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`AutocorrelationError::TruncationNotFound`] if no complete
    /// nonpositive pair is available, including ACFs containing only lag zero.
    /// Returns [`AutocorrelationError::NonPositiveTime`] if the resulting time
    /// is zero or negative. Neither condition is silently clamped or accepted.
    #[inline]
    pub fn integrated_time(&self) -> Result<IntegratedAutocorrelationTime, AutocorrelationError> {
        let pairs = self.values.as_chunks::<2>().0;
        let (positive_pairs, _) = pairs.split_once(|&[even, odd]| even + odd <= 0.0).ok_or(
            AutocorrelationError::TruncationNotFound {
                max_lag: self.values.len() - 1,
            },
        )?;
        let sum = compensated_sum(positive_pairs.iter().scan(
            f64::INFINITY,
            |minimum_pair, &[even, odd]| {
                *minimum_pair = minimum_pair.min(even + odd);
                Some(*minimum_pair)
            },
        ));
        let estimate = sum.mul_add(2.0, -1.0);
        if estimate <= 0.0 {
            return Err(AutocorrelationError::NonPositiveTime);
        }
        Ok(IntegratedAutocorrelationTime {
            estimate,
            window: 2 * positive_pairs.len() - 1,
            sample_count: self.sample_count,
        })
    }
}

/// A positive initial-monotone-sequence estimate and its retained lag window.
///
/// Constructed only by [`Autocorrelation::integrated_time`]. This is an
/// estimate for one observable, not a convergence certificate for a chain.
/// Use [`Self::effective_sample_size`] to express it as an independent-sample
/// equivalent for the observable mean, and [`Self::effective_sample_size_per_second`]
/// to compare measured sampling efficiency. These calculations reuse this
/// summary without retaining or recomputing the ACF.
///
/// # Examples
///
/// This short arithmetic fixture illustrates the units and metadata, not
/// sufficient trace length for scientific inference.
///
/// ```
/// use markov_chain_monte_carlo::prelude::{Autocorrelation, AutocorrelationError};
///
/// let samples = [1.0, 2.0, 3.0, 4.0];
/// let time = Autocorrelation::estimate(&samples, 3)?.integrated_time()?;
/// assert_eq!(time.sample_count(), samples.len());
/// assert_eq!(time.window(), 1);
/// assert!((time.estimate() - 1.5).abs() < 1e-14);
/// assert!((time.effective_sample_size() - 8.0 / 3.0).abs() < 1e-14);
/// # Ok::<(), AutocorrelationError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct IntegratedAutocorrelationTime {
    estimate: f64,
    window: usize,
    sample_count: usize,
}

impl IntegratedAutocorrelationTime {
    /// Estimated time in recorded-sample intervals; independent samples have true time one.
    #[must_use]
    pub const fn estimate(self) -> f64 {
        self.estimate
    }

    /// Largest retained lag (odd); the following complete pair caused truncation.
    #[must_use]
    pub const fn window(self) -> usize {
        self.window
    }

    /// Number of input samples used to estimate the ACF.
    #[must_use]
    pub const fn sample_count(self) -> usize {
        self.sample_count
    }

    /// Effective sample size for this scalar mean, `N / tau`.
    ///
    /// Uses the retained sample count and time in recorded-sample intervals.
    /// The result is a positive, finite, dimensionless estimate in effective
    /// samples, computed in constant time without allocation. It uses
    /// [`Self::sample_count`] and [`Self::estimate`]; multiplying the time by
    /// a thinning interval before dividing would mix incompatible units.
    /// Anticorrelated samples can give ESS greater than `N`; no
    /// cap is imposed. This inherits the stationarity, reversibility, finite
    /// variance, and trace-length limitations of [`Autocorrelation::integrated_time`].
    /// It is a single-chain mean ESS, not rank-normalized bulk or tail ESS.
    /// Compare independent chains with [`crate::SplitRhat`] as a separate
    /// diagnostic; do not concatenate chains into one ACF input.
    ///
    /// # Examples
    ///
    /// A short anticorrelated arithmetic fixture shows why ESS is not capped
    /// at the number of recorded samples. Its size is not adequate for inference.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{Autocorrelation, AutocorrelationError};
    ///
    /// let samples = [3.0, -1.0, -1.0, -1.0];
    /// let time = Autocorrelation::estimate(&samples, 3)?.integrated_time()?;
    /// assert!((time.effective_sample_size() - 4.8).abs() < 1e-14);
    /// assert_eq!(time.sample_count(), 4);
    /// # Ok::<(), AutocorrelationError>(())
    /// ```
    #[must_use]
    pub fn effective_sample_size(self) -> f64 {
        count_as_f64(self.sample_count) / self.estimate
    }

    /// Effective samples per wall-clock second, `ESS / elapsed.as_secs_f64()`.
    ///
    /// Supply the measured duration for producing exactly the analyzed samples,
    /// including transitions skipped by thinning. The caller chooses whether
    /// to include warmup, observation, or other overhead and must record that
    /// scope when comparing runs. For example, use [`std::time::Instant`] to
    /// measure production after warmup, then analyze those production samples.
    /// A duration covering a larger run cannot time a subsequently selected
    /// subset. No timing is inferred from sample counts.
    ///
    /// The result is positive and finite, in effective samples per second.
    /// The calculation takes constant time and allocates nothing; the underlying
    /// ESS has the assumptions and limits of [`Self::effective_sample_size`].
    /// Do not divide summed per-chain ESS by summed durations and label it a
    /// parallel throughput rate; use the actual wall time for that workload.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use markov_chain_monte_carlo::prelude::{Autocorrelation, AutocorrelationError, EssRateError};
    ///
    /// let time = Autocorrelation::estimate(&[1.0, 2.0, 3.0, 4.0], 3)?.integrated_time()?;
    /// assert!((time.effective_sample_size() - 8.0 / 3.0).abs() < 1e-14);
    /// // Illustrative duration; use the measured duration of the analyzed run.
    /// let rate = time.effective_sample_size_per_second(Duration::from_secs(2));
    /// assert!(matches!(rate, Ok(value) if (value - 4.0 / 3.0).abs() < 1e-14));
    /// assert_eq!(time.effective_sample_size_per_second(Duration::ZERO), Err(EssRateError));
    /// # Ok::<(), AutocorrelationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`EssRateError`] when `elapsed` is zero.
    pub fn effective_sample_size_per_second(self, elapsed: Duration) -> Result<f64, EssRateError> {
        if elapsed.is_zero() {
            return Err(EssRateError);
        }
        Ok(self.effective_sample_size() / elapsed.as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::Autocorrelation;

    #[test]
    fn monotone_pairs_and_ignored_unpaired_tail() {
        // Raw pairs: 1.5, 0.5, 0.75, 0.875, -0.25, 0.5. Both rising
        // pairs must use the cumulative minimum 0.5, not just their neighbor.
        // The negative pair stops the sequence despite later positive values.
        let values = [
            1.0, 0.5, 0.25, 0.25, 0.5, 0.25, 0.5, 0.375, -0.5, 0.25, 0.25, 0.25, 0.75,
        ];
        let acf = Autocorrelation {
            values: values.to_vec(),
            sample_count: 100,
        };
        let time = acf.integrated_time().unwrap();
        assert_relative_eq!(time.estimate(), 5.0);
        assert_eq!(time.window(), 7);
        assert_eq!(time.sample_count(), 100);
        assert_eq!(acf.values(), values);
        assert_eq!(acf.integrated_time().unwrap(), time);
    }

    #[test]
    fn exactly_zero_pair_stops_before_later_positive_pairs() {
        let acf = Autocorrelation {
            values: vec![1.0, 0.5, 0.25, -0.25, 0.25, 0.25],
            sample_count: 100,
        };
        let time = acf.integrated_time().unwrap();
        assert_relative_eq!(time.estimate(), 2.0);
        assert_eq!(time.window(), 1);
        assert_eq!(time.sample_count(), 100);
    }
}

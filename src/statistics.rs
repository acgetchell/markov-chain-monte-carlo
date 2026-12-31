//! Streaming statistics for MCMC measurements.

use core::hint::cold_path;

use std::{error::Error, fmt};

use crate::{
    TryAccumulator,
    numerics::{count_as_f64, finite_sum_with_roundoff},
};

/// Errors from fallible statistical accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StatisticsError {
    /// A measurement sample was NaN.
    NanSample,
    /// A measurement sample was infinite.
    InfiniteSample,
    /// The sample count cannot represent another observation.
    CountOverflow,
    /// Updating the running mean produced NaN.
    NanMean,
    /// Updating the running mean produced infinity.
    InfiniteMean,
    /// Updating the variance accumulator produced NaN.
    NanVarianceAccumulator,
    /// Updating the variance accumulator produced infinity.
    InfiniteVarianceAccumulator,
}

impl fmt::Display for StatisticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NanSample => write!(f, "statistics sample was NaN"),
            Self::InfiniteSample => write!(f, "statistics sample was infinite"),
            Self::CountOverflow => write!(f, "statistics sample count is exhausted"),
            Self::NanMean => write!(f, "online mean became NaN while updating statistics"),
            Self::InfiniteMean => {
                write!(f, "online mean became infinite while updating statistics")
            }
            Self::NanVarianceAccumulator => {
                write!(
                    f,
                    "online variance accumulator became NaN while updating statistics"
                )
            }
            Self::InfiniteVarianceAccumulator => {
                write!(
                    f,
                    "online variance accumulator became infinite while updating statistics"
                )
            }
        }
    }
}

impl Error for StatisticsError {}

/// Finite measurement accepted by the public fallible statistics APIs.
///
/// Keeping this proof type private makes raw `f64` parsing a boundary concern:
/// once a sample reaches the online formulas or binning hierarchy, downstream
/// helpers can rely on it not being `NaN` or infinite.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FiniteSample(f64);

impl FiniteSample {
    /// Parse a raw measurement into a finite sample.
    #[inline]
    const fn new(sample: f64) -> Result<Self, StatisticsError> {
        if sample.is_nan() {
            cold_path();
            return Err(StatisticsError::NanSample);
        }
        if sample.is_infinite() {
            cold_path();
            return Err(StatisticsError::InfiniteSample);
        }
        Ok(Self(sample))
    }

    /// Whether binning must propagate a constant without forming block sums.
    fn constant_only(self) -> bool {
        // Above 2^576 even one ulp of variation would overflow the raw
        // variance accumulator. The raw level checks this first. Propagate
        // such constant samples directly, including f64::MAX. Otherwise
        // even 2^64 terms fit in the unscaled sums and integer products.
        self.0.abs() > f64::from_bits((1023 + 576) << 52)
    }

    /// Return the validated raw measurement for floating-point arithmetic.
    const fn into_inner(self) -> f64 {
        self.0
    }
}

/// Validate the floating-point state produced by one Welford update.
///
/// This separates bad input samples from arithmetic overflow or invalid
/// accumulator state, which makes streaming errors more useful to debug.
#[inline]
const fn check_stats(stats: &OnlineStats) -> Result<(), StatisticsError> {
    if stats.mean.is_nan() {
        cold_path();
        return Err(StatisticsError::NanMean);
    }
    if stats.mean.is_infinite() {
        cold_path();
        return Err(StatisticsError::InfiniteMean);
    }
    if stats.m2.is_nan() {
        cold_path();
        return Err(StatisticsError::NanVarianceAccumulator);
    }
    if stats.m2.is_infinite() {
        cold_path();
        return Err(StatisticsError::InfiniteVarianceAccumulator);
    }
    Ok(())
}

/// Online mean and variance accumulator using Welford's algorithm.
///
/// `OnlineStats` updates in constant memory and is suitable for long
/// production runs where retaining every measurement would be expensive.
/// Measurements enter through [`try_push`](Self::try_push),
/// [`try_extend`](Self::try_extend), or [`try_from_iter`](Self::try_from_iter)
/// so invalid floating-point values are rejected before they can become part of
/// the accumulator state.
///
/// The accumulator retains the mean's rounding error so variance can
/// resolve variation between nearby values even when the mean rounds to one
/// of the samples. Power-of-two scaling keeps tiny deviations representable
/// when squared, even for block means with a large common offset. Standard
/// deviations and standard errors can remain positive when the variance
/// rounds to zero.
///
/// # Examples
///
/// ```
/// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
///
/// let mut stats = OnlineStats::new();
/// stats.try_extend([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])?;
///
/// assert_eq!(stats.count(), 8);
/// assert_eq!(stats.mean(), Some(5.0));
/// assert_eq!(stats.population_variance(), Some(4.0));
/// # Ok::<(), StatisticsError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct OnlineStats {
    count: usize,
    mean: f64,
    mean_roundoff: f64,
    m2: f64,
    mean_scaled: bool,
    m2_scaled: bool,
}

impl OnlineStats {
    // One factor protects small mean differences through division.
    // A second protects tiny differences when forming their squares.
    const SCALE: f64 = f64::from_bits((1023 + 384) << 52);
    const DEVIATION_SCALE: f64 = Self::SCALE * Self::SCALE;
    const SMALL_SAMPLE_LIMIT: f64 = 1.0 / Self::SCALE;

    /// Create an empty accumulator.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::OnlineStats;
    ///
    /// let stats = OnlineStats::new();
    /// assert!(stats.is_empty());
    /// ```
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            mean_roundoff: 0.0,
            m2: 0.0,
            mean_scaled: false,
            m2_scaled: false,
        }
    }

    /// Build an accumulator from finite samples.
    ///
    /// This validates every sample and leaves no partially constructed
    /// accumulator behind on error.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// assert_eq!(
    ///     OnlineStats::try_from_iter([1.0, f64::NAN]),
    ///     Err(StatisticsError::NanSample)
    /// );
    ///
    /// let stats = OnlineStats::try_from_iter([1.0, 3.0])?;
    /// assert_eq!(stats.mean(), Some(2.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`StatisticsError::NanSample`] or
    /// [`StatisticsError::InfiniteSample`] for the first non-finite input
    /// sample.
    ///
    /// Returns [`StatisticsError::NanMean`], [`StatisticsError::InfiniteMean`],
    /// [`StatisticsError::NanVarianceAccumulator`], or
    /// [`StatisticsError::InfiniteVarianceAccumulator`] if Welford's update
    /// produces non-finite accumulator state.  No partially constructed
    /// accumulator is returned on error. Returns [`StatisticsError::CountOverflow`]
    /// if the input contains more observations than the sample count can represent.
    pub fn try_from_iter(iter: impl IntoIterator<Item = f64>) -> Result<Self, StatisticsError> {
        let mut stats = Self::new();
        stats.try_extend(iter)?;
        Ok(stats)
    }

    /// Apply one already validated sample to Welford state.
    ///
    /// Public callers reach this only through [`Self::try_push`], which stages
    /// the mutation and rejects non-finite arithmetic before committing it.
    #[inline]
    fn push_sample(&mut self, sample: FiniteSample) -> Result<(), StatisticsError> {
        self.count = self
            .count
            .checked_add(1)
            .ok_or(StatisticsError::CountOverflow)?;
        let value = sample.into_inner();
        let small = value.abs() <= Self::SMALL_SAMPLE_LIMIT;
        if self.count == 1 {
            self.mean_scaled = small;
            self.m2_scaled = small;
            self.mean = if small { value * Self::SCALE } else { value };
            return Ok(());
        }
        if self.mean_scaled && !small {
            self.mean /= Self::SCALE;
            self.mean_roundoff /= Self::SCALE;
            self.mean_scaled = false;
        }
        let sample = if self.mean_scaled {
            value * Self::SCALE
        } else {
            value
        };
        let delta = (sample - self.mean) - self.mean_roundoff;
        let increment = delta / count_as_f64(self.count) + self.mean_roundoff;
        // A nonfinite mean invalidates the staged update in check_stats,
        // regardless of its residual or the resulting variance.
        (self.mean, self.mean_roundoff) = finite_sum_with_roundoff(self.mean, increment);
        let delta_after = (sample - self.mean) - self.mean_roundoff;
        self.accumulate_deviations(delta, delta_after);
        Ok(())
    }

    fn accumulate_deviations(&mut self, before: f64, after: f64) {
        if self.m2_scaled {
            // In mean units, a deviation of 1 represents 2^-384. At most
            // 2^64 products of magnitude 2^768 fit comfortably in binary64.
            if self.mean_scaled && before.abs().max(after.abs()) <= 1.0 {
                self.m2 = (before * Self::SCALE).mul_add(after * Self::SCALE, self.m2);
                return;
            }
            self.m2 = self.m2 / Self::DEVIATION_SCALE / Self::DEVIATION_SCALE;
            self.m2_scaled = false;
        }
        self.m2 = self
            .unscale_mean(before)
            .mul_add(self.unscale_mean(after), self.m2);
    }

    fn unscale_mean(&self, value: f64) -> f64 {
        if self.mean_scaled {
            value / Self::SCALE
        } else {
            value
        }
    }

    /// Convert a first-order spread from the variance accumulator to sample units.
    fn in_sample_units(&self, value: f64) -> f64 {
        if self.m2_scaled {
            value / Self::DEVIATION_SCALE
        } else {
            value
        }
    }

    fn variance(&self, degrees_of_freedom: usize) -> f64 {
        let variance = self.m2 / count_as_f64(degrees_of_freedom);
        self.in_sample_units(self.in_sample_units(variance))
    }

    /// Add one finite sample to the accumulator.
    ///
    /// The accumulator is unchanged on error.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let mut stats = OnlineStats::new();
    /// assert_eq!(stats.try_push(f64::NAN), Err(StatisticsError::NanSample));
    /// assert!(stats.is_empty());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`StatisticsError::NanSample`] or
    /// [`StatisticsError::InfiniteSample`] if `sample` is non-finite.
    ///
    /// Returns [`StatisticsError::NanMean`], [`StatisticsError::InfiniteMean`],
    /// [`StatisticsError::NanVarianceAccumulator`], or
    /// [`StatisticsError::InfiniteVarianceAccumulator`] if Welford's update
    /// produces non-finite accumulator state. Returns [`StatisticsError::CountOverflow`]
    /// if the sample count cannot represent another observation.
    #[inline]
    pub fn try_push(&mut self, sample: f64) -> Result<(), StatisticsError> {
        let sample = FiniteSample::new(sample)?;
        let mut next = *self;
        next.push_sample(sample)?;
        check_stats(&next)?;
        *self = next;
        Ok(())
    }

    /// Add finite samples to the accumulator.
    ///
    /// The accumulator retains samples accepted before the first error.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let mut stats = OnlineStats::new();
    /// let err = stats.try_extend([1.0, 2.0, f64::NAN, 4.0]);
    ///
    /// assert_eq!(err, Err(StatisticsError::NanSample));
    /// assert_eq!(stats.count(), 2);
    /// assert_eq!(stats.mean(), Some(1.5));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`StatisticsError::NanSample`] or
    /// [`StatisticsError::InfiniteSample`] for the first non-finite input
    /// sample.
    ///
    /// Returns [`StatisticsError::NanMean`], [`StatisticsError::InfiniteMean`],
    /// [`StatisticsError::NanVarianceAccumulator`], or
    /// [`StatisticsError::InfiniteVarianceAccumulator`] if Welford's update
    /// produces non-finite accumulator state.  Samples accepted before the error
    /// remain in the accumulator. Returns [`StatisticsError::CountOverflow`] if
    /// another observation would exceed the maximum sample count.
    pub fn try_extend(
        &mut self,
        iter: impl IntoIterator<Item = f64>,
    ) -> Result<(), StatisticsError> {
        for sample in iter {
            self.try_push(sample)?;
        }
        Ok(())
    }

    /// Remove all accumulated samples.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let mut stats = OnlineStats::try_from_iter([1.0, 2.0])?;
    /// stats.clear();
    /// assert_eq!(stats.count(), 0);
    /// # Ok::<(), StatisticsError>(())
    /// ```
    pub const fn clear(&mut self) {
        *self = Self::new();
    }

    /// Number of accumulated samples.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let stats = OnlineStats::try_from_iter([1.0, 2.0, 3.0])?;
    /// assert_eq!(stats.count(), 3);
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Whether the accumulator is empty.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let mut stats = OnlineStats::new();
    /// assert!(stats.is_empty());
    /// stats.try_push(1.0)?;
    /// assert!(!stats.is_empty());
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Current sample mean.
    ///
    /// Returns `None` until at least one sample has been added.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let stats = OnlineStats::try_from_iter([2.0, 4.0])?;
    /// assert_eq!(stats.mean(), Some(3.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| self.unscale_mean(self.mean))
    }

    /// Population variance, using `n` in the denominator.
    ///
    /// Returns `None` until at least one sample has been added.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let stats = OnlineStats::try_from_iter([1.0, 3.0])?;
    /// assert_eq!(stats.population_variance(), Some(1.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn population_variance(&self) -> Option<f64> {
        (self.count > 0).then(|| self.variance(self.count))
    }

    /// Sample variance, using `n - 1` in the denominator.
    ///
    /// Returns `None` until at least two samples have been added.
    /// This is an unbiased variance estimator for independent, identically
    /// distributed samples with finite variance; it does not correct for MCMC
    /// autocorrelation.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let stats = OnlineStats::try_from_iter([1.0, 3.0])?;
    /// assert_eq!(stats.sample_variance(), Some(2.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn sample_variance(&self) -> Option<f64> {
        (self.count > 1).then(|| self.variance(self.count - 1))
    }

    /// Population standard deviation.
    ///
    /// Returns `None` until at least one sample has been added.
    /// For tiny samples this can be positive even when [`Self::population_variance`] rounds to zero.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let stats = OnlineStats::try_from_iter([1.0, 3.0])?;
    /// assert_eq!(stats.population_std_dev(), Some(1.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn population_std_dev(&self) -> Option<f64> {
        (self.count > 0).then(|| self.in_sample_units((self.m2 / count_as_f64(self.count)).sqrt()))
    }

    /// Sample standard deviation, using `n - 1` in the variance estimate.
    ///
    /// Returns `None` until at least two samples have been added.
    /// For tiny samples this can be positive even when [`Self::sample_variance`] rounds to zero.
    /// Taking the square root does not preserve the unbiasedness of the
    /// variance estimator, even for independent samples.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let stats = OnlineStats::try_from_iter([1.0, 3.0])?;
    /// assert_eq!(stats.sample_std_dev(), Some(2.0_f64.sqrt()));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn sample_std_dev(&self) -> Option<f64> {
        (self.count > 1)
            .then(|| self.in_sample_units((self.m2 / count_as_f64(self.count - 1)).sqrt()))
    }

    /// Naive standard error of the mean, ignoring autocorrelation.
    ///
    /// Returns `None` until at least two samples have been added. The calculation
    /// uses the scaled variance and can resolve a positive error even when [`Self::sample_variance`] rounds to zero.
    /// For autocorrelated MCMC measurements, prefer [`BinningAnalysis`] and
    /// inspect the blocked standard-error estimates.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
    ///
    /// let stats = OnlineStats::try_from_iter([1.0, 3.0])?;
    /// assert_eq!(stats.standard_error(), Some(1.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn standard_error(&self) -> Option<f64> {
        (self.count > 1).then(|| {
            let variance = self.m2 / count_as_f64(self.count - 1);
            self.in_sample_units((variance / count_as_f64(self.count)).sqrt())
        })
    }
}

impl Default for OnlineStats {
    fn default() -> Self {
        Self::new()
    }
}

impl TryAccumulator<f64> for OnlineStats {
    type Error = StatisticsError;

    #[inline]
    fn try_push(&mut self, sample: f64) -> Result<(), Self::Error> {
        Self::try_push(self, sample)
    }
}

/// Standard-error estimate at one binning level.
///
/// A level stores the statistics of completed block means for a fixed block
/// size.  The standard error is the standard deviation of those block means
/// divided by the square root of the number of completed blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct BinningEstimate {
    block_size: usize,
    block_count: usize,
    mean: f64,
    sample_variance: Option<f64>,
    standard_error: Option<f64>,
}

impl BinningEstimate {
    /// Number of original samples per block at this level.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=4).map(f64::from))?;
    /// assert_eq!(bins.estimates().nth(1).map(|estimate| estimate.block_size()), Some(2));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of completed block means included in this estimate.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=4).map(f64::from))?;
    /// assert_eq!(bins.estimates().next().map(|estimate| estimate.block_count()), Some(4));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn block_count(&self) -> usize {
        self.block_count
    }

    /// Mean of the completed block means.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=4).map(f64::from))?;
    /// assert_eq!(bins.estimates().next().map(|estimate| estimate.mean()), Some(2.5));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Sample variance of the completed block means, using `block_count - 1`.
    ///
    /// Returns `None` until at least two completed blocks exist at this level.
    /// Residual correlation between blocks can still bias this estimate.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=4).map(f64::from))?;
    /// assert_eq!(
    ///     bins.estimates().nth(2).and_then(|estimate| estimate.sample_variance()),
    ///     None
    /// );
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn sample_variance(&self) -> Option<f64> {
        self.sample_variance
    }

    /// Estimated standard error of the overall mean at this block size.
    ///
    /// Returns `None` until at least two completed blocks exist at this level.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=4).map(f64::from))?;
    /// assert!(
    ///     bins.estimates()
    ///         .next()
    ///         .and_then(|estimate| estimate.standard_error())
    ///         .is_some()
    /// );
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn standard_error(&self) -> Option<f64> {
        self.standard_error
    }
}

/// A nonoverlapping floating-point expansion, in original sample units.
/// The two largest components stay inline. Smaller terms survive until
/// subtraction even when several widely separated offsets cancel. The
/// binary64 exponent range bounds the number of nonzero components.
#[derive(Debug, Default, Clone, PartialEq)]
struct BlockSum {
    high: f64,
    low: f64,
    tail: Vec<f64>,
}

impl BlockSum {
    fn single(high: f64) -> Self {
        Self {
            high,
            ..Self::default()
        }
    }

    fn is_single(&self) -> bool {
        self.low == 0.0 && self.tail.is_empty()
    }

    fn terms(&self) -> impl Iterator<Item = f64> + '_ {
        self.tail.iter().copied().chain([self.low, self.high])
    }

    // Grow the expansion from smallest to largest. Every addition passes
    // the rounded sum upward and retains its exact nonzero remainder.
    fn add(&mut self, mut value: f64) {
        if value == 0.0 {
            return;
        }
        // With no smaller terms there is only one addition to perform.
        if self.is_single() {
            (self.high, self.low) = finite_sum_with_roundoff(value, self.high);
            return;
        }
        self.tail.retain_mut(|term| {
            (value, *term) = finite_sum_with_roundoff(value, *term);
            *term != 0.0
        });
        let (carry, error) = finite_sum_with_roundoff(value, self.low);
        if error != 0.0 {
            self.tail.push(error);
        }
        (self.high, self.low) = finite_sum_with_roundoff(carry, self.high);
        if self.high == 0.0 {
            self.high = self.tail.pop().unwrap_or_default();
        }
        if self.low == 0.0 {
            self.low = self.tail.pop().unwrap_or_default();
        }
    }

    fn merge(&mut self, other: &Self) {
        if other.is_single() {
            self.add(other.high);
            return;
        }
        for term in other.terms() {
            self.add(term);
        }
    }

    /// Multiply by an integer without losing the product's rounding error.
    fn scaled_by_count(&self, n: usize) -> Self {
        // Split counts before conversion so counts above 2^53 also work.
        let upper = n & !0x03ff_ffff;
        if upper == 0 && self.is_single() {
            // One exact count chunk and one term fit in the inline expansion.
            let factor = count_as_f64(n);
            let high = self.high * factor;
            let low = self.high.mul_add(factor, -high);
            return Self {
                high,
                low,
                tail: Vec::new(),
            };
        }
        let mut result = Self::default();
        for count in [n - upper, upper] {
            if count == 0 {
                continue;
            }
            let factor = count_as_f64(count);
            for term in self.terms() {
                let product = term * factor;
                result.add(term.mul_add(factor, -product));
                result.add(product);
            }
        }
        result
    }

    /// Return n times this block's sum minus the sum of the n earlier blocks.
    fn difference(&self, n: usize, total: &Self) -> f64 {
        let mut diff = self.scaled_by_count(n);
        if diff.is_single() && total.is_single() {
            return diff.high - total.high;
        }
        for term in total.terms() {
            diff.add(-term);
        }
        diff.terms().sum()
    }
}

#[derive(Debug, Clone, PartialEq)]
struct BinningLevel {
    block_size: usize,
    stats: OnlineStats,
    pending: Option<BlockSum>,
    total: BlockSum,
}

impl BinningLevel {
    /// Create one level for completed block means of `block_size` samples.
    ///
    /// The binning hierarchy grows lazily, so this is called only when a sample
    /// first reaches a previously unused block size.
    fn new(block_size: usize) -> Self {
        Self {
            block_size,
            stats: OnlineStats::new(),
            pending: None,
            total: BlockSum::default(),
        }
    }

    /// Build the public estimate for this level when at least one block exists.
    ///
    /// `pending` is not added separately here because it has already been
    /// included in this level's statistics.  It is only pending for pairing into
    /// the next coarser level.
    fn estimate(&self) -> Option<BinningEstimate> {
        let mean = self.stats.mean()?;
        Some(BinningEstimate {
            block_size: self.block_size,
            block_count: self.stats.count(),
            mean,
            sample_variance: self.stats.sample_variance(),
            standard_error: self.stats.standard_error(),
        })
    }

    /// Compute both Welford deviations from the same difference of sums.
    /// For block sum X, block size b and previous total S from n blocks,
    /// these are (nX-S)/(bn) and (nX-S)/(b(n+1)), respectively. Never
    /// subtract a rounded midpoint from one of two almost equal means.
    fn record_block(&mut self, block: &BlockSum) -> Result<(), StatisticsError> {
        let previous = self.stats.count;
        let count = previous
            .checked_add(1)
            .ok_or(StatisticsError::CountOverflow)?;
        let scale = OnlineStats::SCALE / count_as_f64(self.block_size);
        let mean_changed = if previous == 0 {
            self.stats.mean_scaled = true;
            self.stats.m2_scaled = true;
            true
        } else {
            let difference = block.difference(previous, &self.total) * scale;
            self.stats.accumulate_deviations(
                difference / count_as_f64(previous),
                difference / count_as_f64(count),
            );
            difference != 0.0
        };
        self.total.merge(block);
        // Recomputing an unchanged mean can introduce a rounding error
        // when a repeated block's sum is multiplied by an odd count.
        if mean_changed {
            self.stats.mean = self.total.terms().sum::<f64>() * scale / count_as_f64(count);
        }
        self.stats.count = count;
        Ok(())
    }

    fn push_block(
        &mut self,
        block: BlockSum,
        sample: FiniteSample,
    ) -> Result<Option<BlockSum>, StatisticsError> {
        let constant_only = sample.constant_only();
        if constant_only {
            self.stats.push_sample(sample)?;
        } else {
            self.record_block(&block)?;
        }
        check_stats(&self.stats)?;
        if let Some(mut previous) = self.pending.take() {
            if !constant_only {
                previous.merge(&block);
            }
            Ok(Some(previous))
        } else {
            self.pending = Some(block);
            Ok(None)
        }
    }
}

/// Streaming binning analysis for autocorrelation-corrected error estimates.
///
/// Each pushed sample updates a hierarchy of power-of-two block means.  The
/// level with block size 1 matches the naive standard error.  Coarser levels
/// estimate the error after progressively averaging nearby correlated samples;
/// once the estimates plateau, that value is the usual binning estimate for the
/// standard error of an MCMC mean. See the blocking method of
/// [Flyvbjerg and Petersen (1989)](https://doi.org/10.1063/1.457480).
///
/// Measurements enter through [`try_push`](Self::try_push),
/// [`try_extend`](Self::try_extend), or [`try_from_iter`](Self::try_from_iter)
/// so invalid floating-point values are rejected before they can become part of
/// the binning hierarchy.
///
/// The hierarchy retains logarithmically many levels and does not retain the
/// original samples, so memory grows as `O(log n)` for `n` measurements.
///
/// # Examples
///
/// ```
/// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
///
/// let mut bins = BinningAnalysis::new();
/// bins.try_extend((1..=8).map(f64::from))?;
///
/// let estimates: Vec<_> = bins.estimates().collect();
/// assert_eq!(estimates[0].block_size(), 1);
/// assert_eq!(estimates[1].block_size(), 2);
/// assert_eq!(estimates[2].block_size(), 4);
/// assert_eq!(bins.mean(), Some(4.5));
/// # Ok::<(), StatisticsError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct BinningAnalysis {
    count: usize,
    levels: Vec<BinningLevel>,
    staged_levels: Vec<BinningLevel>,
}

impl BinningAnalysis {
    /// Create an empty binning analysis.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::BinningAnalysis;
    ///
    /// let bins = BinningAnalysis::new();
    /// assert!(bins.is_empty());
    /// ```
    pub const fn new() -> Self {
        Self {
            count: 0,
            levels: Vec::new(),
            staged_levels: Vec::new(),
        }
    }

    /// Build a binning analysis from finite samples.
    ///
    /// This validates every sample and leaves no partially constructed analysis
    /// behind on error.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// assert_eq!(
    ///     BinningAnalysis::try_from_iter([1.0, f64::INFINITY]),
    ///     Err(StatisticsError::InfiniteSample)
    /// );
    ///
    /// let bins = BinningAnalysis::try_from_iter([1.0, 2.0, 3.0])?;
    /// assert_eq!(bins.mean(), Some(2.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`StatisticsError::NanSample`] or
    /// [`StatisticsError::InfiniteSample`] for the first non-finite input
    /// sample.
    ///
    /// Returns [`StatisticsError::NanMean`], [`StatisticsError::InfiniteMean`],
    /// [`StatisticsError::NanVarianceAccumulator`], or
    /// [`StatisticsError::InfiniteVarianceAccumulator`] if any binning-level
    /// accumulator update produces non-finite state.  No partially constructed
    /// analysis is returned on error. Returns [`StatisticsError::CountOverflow`]
    /// if the input contains more observations than the sample count can represent.
    pub fn try_from_iter(iter: impl IntoIterator<Item = f64>) -> Result<Self, StatisticsError> {
        let mut analysis = Self::new();
        analysis.try_extend(iter)?;
        Ok(analysis)
    }

    /// Add one finite measurement.
    ///
    /// The analysis is unchanged on error.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let mut bins = BinningAnalysis::new();
    /// assert_eq!(bins.try_push(f64::INFINITY), Err(StatisticsError::InfiniteSample));
    /// assert!(bins.is_empty());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`StatisticsError::NanSample`] or
    /// [`StatisticsError::InfiniteSample`] if `sample` is non-finite.
    ///
    /// Returns [`StatisticsError::NanMean`], [`StatisticsError::InfiniteMean`],
    /// [`StatisticsError::NanVarianceAccumulator`], or
    /// [`StatisticsError::InfiniteVarianceAccumulator`] if any staged
    /// binning-level accumulator update produces non-finite state. Returns
    /// [`StatisticsError::CountOverflow`] if another observation would exceed a count's maximum.
    pub fn try_push(&mut self, sample: f64) -> Result<(), StatisticsError> {
        let sample = FiniteSample::new(sample)?;
        let next_count = self
            .count
            .checked_add(1)
            .ok_or(StatisticsError::CountOverflow)?;

        // The raw level never needs an expansion for a pending sample.
        // Stage just its statistics locally until any coarser updates succeed.
        let raw = self.levels.first();
        let mut stats = raw.map_or_else(OnlineStats::new, |level| level.stats);
        stats.push_sample(sample)?;
        check_stats(&stats)?;

        if let Some(previous) = raw.and_then(|level| level.pending.as_ref()) {
            let mut pair = BlockSum::single(previous.high);
            if !sample.constant_only() {
                pair.add(sample.into_inner());
            }
            self.stage_push(sample, pair)?;
            for (level_index, level) in (1..).zip(self.staged_levels.drain(..)) {
                if level_index == self.levels.len() {
                    self.levels.push(level);
                } else {
                    self.levels[level_index] = level;
                }
            }
            self.levels[0].pending = None;
        } else {
            if self.levels.is_empty() {
                self.levels.push(BinningLevel::new(1));
            }
            self.levels[0].pending = Some(BlockSum::single(sample.into_inner()));
        }
        self.levels[0].stats = stats;
        self.count = next_count;
        Ok(())
    }

    /// Add finite measurements to the analysis.
    ///
    /// The analysis retains samples accepted before the first error.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let mut bins = BinningAnalysis::new();
    /// let err = bins.try_extend([1.0, 2.0, f64::INFINITY, 4.0]);
    ///
    /// assert_eq!(err, Err(StatisticsError::InfiniteSample));
    /// assert_eq!(bins.count(), 2);
    /// assert_eq!(bins.mean(), Some(1.5));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`StatisticsError::NanSample`] or
    /// [`StatisticsError::InfiniteSample`] for the first non-finite input
    /// sample.
    ///
    /// Returns [`StatisticsError::NanMean`], [`StatisticsError::InfiniteMean`],
    /// [`StatisticsError::NanVarianceAccumulator`], or
    /// [`StatisticsError::InfiniteVarianceAccumulator`] if any binning-level
    /// accumulator update produces non-finite state.  Samples accepted before the
    /// error remain in the analysis. Returns [`StatisticsError::CountOverflow`]
    /// if another observation would exceed a count's maximum.
    pub fn try_extend(
        &mut self,
        iter: impl IntoIterator<Item = f64>,
    ) -> Result<(), StatisticsError> {
        for sample in iter {
            self.try_push(sample)?;
        }
        Ok(())
    }

    /// Remove all accumulated samples and bins.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let mut bins = BinningAnalysis::try_from_iter([1.0, 2.0])?;
    /// bins.clear();
    /// assert!(bins.is_empty());
    /// # Ok::<(), StatisticsError>(())
    /// ```
    pub fn clear(&mut self) {
        self.count = 0;
        self.levels.clear();
        self.staged_levels.clear();
    }

    /// Number of original measurements pushed into the analysis.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter([1.0, 2.0, 3.0])?;
    /// assert_eq!(bins.count(), 3);
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Whether the analysis contains no measurements.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let mut bins = BinningAnalysis::new();
    /// assert!(bins.is_empty());
    /// bins.try_push(1.0)?;
    /// assert!(!bins.is_empty());
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Mean of all original measurements.
    ///
    /// Returns `None` until at least one sample has been added.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter([1.0, 2.0, 3.0])?;
    /// assert_eq!(bins.mean(), Some(2.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        self.levels.first().and_then(|level| level.stats.mean())
    }

    /// Naive standard error from unblocked samples.
    ///
    /// This ignores autocorrelation and is equivalent to
    /// [`OnlineStats::standard_error`] over the original measurements.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter([1.0, 3.0])?;
    /// assert_eq!(bins.unblocked_standard_error(), Some(1.0));
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn unblocked_standard_error(&self) -> Option<f64> {
        self.levels
            .first()
            .and_then(|level| level.stats.standard_error())
    }

    /// Coarsest available binning estimate with at least two completed blocks.
    ///
    /// This is a convenient single estimate for streaming use.  For production
    /// analysis, inspect [`estimates`](Self::estimates) to confirm that the
    /// standard error has stabilized across block sizes.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=8).map(f64::from))?;
    /// assert_eq!(
    ///     bins.coarsest_estimate().map(|estimate| estimate.block_size()),
    ///     Some(4)
    /// );
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn coarsest_estimate(&self) -> Option<BinningEstimate> {
        self.levels
            .iter()
            .rev()
            .find(|level| level.stats.count() >= 2)
            .and_then(BinningLevel::estimate)
    }

    /// Coarsest available standard error from the binning hierarchy.
    ///
    /// Returns `None` until at least two completed blocks exist at some level.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=4).map(f64::from))?;
    /// assert!(bins.standard_error().is_some());
    /// # Ok::<(), StatisticsError>(())
    /// ```
    #[must_use]
    pub fn standard_error(&self) -> Option<f64> {
        self.coarsest_estimate()
            .and_then(|estimate| estimate.standard_error())
    }

    /// Iterate over estimates from fine to coarse block sizes.
    ///
    /// The iterator includes levels with at least one completed block.  A
    /// level's [`BinningEstimate::standard_error`] is `None` until two
    /// completed blocks are available at that block size.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{BinningAnalysis, StatisticsError};
    ///
    /// let bins = BinningAnalysis::try_from_iter((1..=4).map(f64::from))?;
    /// let block_sizes: Vec<_> = bins.estimates().map(|estimate| estimate.block_size()).collect();
    ///
    /// assert_eq!(block_sizes, vec![1, 2, 4]);
    /// # Ok::<(), StatisticsError>(())
    /// ```
    pub fn estimates(&self) -> impl Iterator<Item = BinningEstimate> + '_ {
        self.levels.iter().filter_map(BinningLevel::estimate)
    }

    /// Stage only the coarser levels reached by a completed pair.
    ///
    /// A single sample only touches a prefix of the binning hierarchy.  Staging
    /// that prefix keeps `try_push` failure-atomic without cloning untouched
    /// coarser levels.
    fn stage_push(
        &mut self,
        sample: FiniteSample,
        mut block: BlockSum,
    ) -> Result<(), StatisticsError> {
        self.staged_levels.clear();
        let mut level_index = 1;
        loop {
            let level = self
                .levels
                .get(level_index)
                .cloned()
                .unwrap_or_else(|| self.new_staged_level());
            let staged = self.staged_levels.push_mut(level);
            let next_block = match staged.push_block(block, sample) {
                Ok(next_block_mean) => next_block_mean,
                Err(err) => {
                    self.staged_levels.clear();
                    return Err(err);
                }
            };

            if let Some(sum) = next_block {
                block = sum;
                level_index += 1;
            } else {
                break;
            }
        }

        Ok(())
    }

    /// Create a lazily allocated level without mutating the visible hierarchy.
    ///
    /// The first staged level receives pairs of individual samples.
    fn new_staged_level(&self) -> BinningLevel {
        let block_size = self
            .staged_levels
            .last()
            .map_or(2, |previous| previous.block_size.saturating_mul(2));

        BinningLevel::new(block_size)
    }
}

impl Default for BinningAnalysis {
    fn default() -> Self {
        Self::new()
    }
}

impl TryAccumulator<f64> for BinningAnalysis {
    type Error = StatisticsError;

    fn try_push(&mut self, sample: f64) -> Result<(), Self::Error> {
        Self::try_push(self, sample)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert_relative_eq!(actual, expected, epsilon = 1e-12);
    }

    #[test]
    fn statistics_error_messages() {
        assert_eq!(
            StatisticsError::NanSample.to_string(),
            "statistics sample was NaN"
        );
        assert_eq!(
            StatisticsError::InfiniteSample.to_string(),
            "statistics sample was infinite"
        );
        assert_eq!(
            StatisticsError::NanMean.to_string(),
            "online mean became NaN while updating statistics"
        );
        assert_eq!(
            StatisticsError::InfiniteMean.to_string(),
            "online mean became infinite while updating statistics"
        );
        assert_eq!(
            StatisticsError::NanVarianceAccumulator.to_string(),
            "online variance accumulator became NaN while updating statistics"
        );
        assert_eq!(
            StatisticsError::InfiniteVarianceAccumulator.to_string(),
            "online variance accumulator became infinite while updating statistics"
        );
    }

    #[test]
    fn online_stats_reports_empty_state() {
        let stats = OnlineStats::new();

        assert!(stats.is_empty());
        assert_eq!(stats.count(), 0);
        assert_eq!(stats.mean(), None);
        assert_eq!(stats.population_variance(), None);
        assert_eq!(stats.sample_variance(), None);
        assert_eq!(stats.standard_error(), None);
    }

    #[test]
    fn exhausted_statistics_counts_preserve_state() {
        let mut stats = OnlineStats {
            count: usize::MAX,
            mean: 1.0,
            ..OnlineStats::new()
        };
        let before = stats;
        assert_eq!(stats.try_push(1.0), Err(StatisticsError::CountOverflow));
        assert_eq!(stats, before);

        let mut bins = BinningAnalysis::try_from_iter([1.0, 2.0, 3.0]).unwrap();
        bins.count = usize::MAX;
        let before = bins.clone();
        assert_eq!(bins.try_push(4.0), Err(StatisticsError::CountOverflow));
        assert_eq!(bins, before);

        // A failed staged level must also preserve pending blocks and clear scratch state.
        bins.count = 3;
        bins.levels[0].stats.count = usize::MAX;
        let before = bins.clone();
        assert_eq!(bins.try_push(4.0), Err(StatisticsError::CountOverflow));
        assert_eq!(bins, before);
        assert_eq!(bins.staged_levels, []);
    }

    #[test]
    fn failed_coarser_level_preserves_pending_samples_for_retry() {
        // The eighth draw finishes a pair and two larger blocks. Fail
        // after staging the pair, before any of the levels can commit.
        let mut bins = BinningAnalysis::try_from_iter((1..=7).map(f64::from)).unwrap();
        let mut reference = bins.clone();
        bins.levels[2].stats.count = usize::MAX;
        let before = bins.clone();
        assert_eq!(bins.try_push(8.0), Err(StatisticsError::CountOverflow));
        assert_eq!(bins, before);
        assert_eq!(bins.staged_levels, []);

        bins.levels[2].stats.count = reference.levels[2].stats.count;
        bins.try_push(8.0).unwrap();
        reference.try_push(8.0).unwrap();
        assert_eq!(bins, reference);
    }

    #[test]
    fn online_stats_matches_known_values() {
        let stats = OnlineStats::try_from_iter([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).unwrap();

        assert_eq!(stats.count(), 8);
        assert_close(stats.mean().unwrap(), 5.0);
        assert_close(stats.population_variance().unwrap(), 4.0);
        assert_close(stats.sample_variance().unwrap(), 32.0 / 7.0);
        assert_close(stats.population_std_dev().unwrap(), 2.0);
        assert_close(stats.standard_error().unwrap(), (4.0_f64 / 7.0).sqrt());
    }

    #[test]
    fn tiny_fluctuations_preserve_standard_deviation_and_standard_error() {
        for amplitude in [2.0_f64.powi(-540), 2.0_f64.powi(-1000), f64::from_bits(8)] {
            let stats = OnlineStats::try_from_iter([-amplitude, amplitude]).unwrap();
            assert_eq!(stats.mean(), Some(0.0));
            assert_eq!(stats.population_variance(), Some(0.0));
            assert_eq!(stats.population_std_dev(), Some(amplitude));
            assert_eq!(stats.sample_std_dev(), Some(2.0_f64.sqrt() * amplitude));
            assert_eq!(stats.standard_error(), Some(amplitude));
            let bins = BinningAnalysis::try_from_iter([-amplitude, amplitude]).unwrap();
            assert_eq!(bins.unblocked_standard_error(), Some(amplitude));
        }
    }

    #[test]
    fn tiny_accumulator_can_resume_in_original_units() {
        let limit = OnlineStats::SMALL_SAMPLE_LIMIT;
        for samples in [
            [-limit, limit, -2.0 * limit, 2.0 * limit],
            [-2.0 * limit, 2.0 * limit, -limit, limit],
        ] {
            let stats = OnlineStats::try_from_iter(samples).unwrap();
            let expected = 2.5 * limit * limit;
            assert_relative_eq!(
                stats.population_variance().unwrap(),
                expected,
                epsilon = 0.0,
                max_relative = f64::EPSILON
            );
            assert_relative_eq!(
                stats.population_std_dev().unwrap(),
                expected.sqrt(),
                epsilon = 0.0,
                max_relative = f64::EPSILON
            );
        }
    }

    #[test]
    fn completed_blocks_preserve_half_ulp_differences() {
        let base = 2.0_f64.powi(53);
        for offsets in [[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]] {
            let reference = BinningAnalysis::try_from_iter(offsets).unwrap();
            let shifted = BinningAnalysis::try_from_iter(offsets.map(|x| x + base)).unwrap();
            // The size-two block means differ by one, even when both round to base.
            let pair = shifted.estimates().nth(1).unwrap();
            assert_eq!(pair.sample_variance(), Some(0.5));
            assert_eq!(pair.standard_error(), Some(0.5));
            assert_eq!(shifted.standard_error(), Some(0.5));
            for bins in [&shifted, &reference] {
                assert!(
                    bins.estimates()
                        .map(|level| level.block_size())
                        .eq([1, 2, 4])
                );
            }
            for (actual, expected) in shifted.estimates().zip(reference.estimates()) {
                assert_eq!(actual.sample_variance(), expected.sample_variance());
                assert_eq!(actual.standard_error(), expected.standard_error());
            }
        }
    }

    #[test]
    fn online_variance_resolves_adjacent_samples_in_either_order() {
        let low = 1.0_f64;
        let high = low.next_up();
        let gap = high - low;
        // One low and three high draws give a sample variance of gap² / 4.
        let expected = (0.5 * gap).powi(2);
        for samples in [[low, high, high, high], [high, high, high, low]] {
            let stats = OnlineStats::try_from_iter(samples).unwrap();
            assert_relative_eq!(
                stats.sample_variance().unwrap(),
                expected,
                epsilon = 0.0,
                max_relative = f64::EPSILON,
            );
            let bins = BinningAnalysis::try_from_iter(samples).unwrap();
            let raw_level = bins.estimates().next().unwrap();
            assert_eq!(raw_level.sample_variance(), stats.sample_variance());
            assert_eq!(raw_level.standard_error(), stats.standard_error());
        }
    }

    #[test]
    fn online_stats_pins_fused_variance_update() {
        let stats = OnlineStats::try_from_iter([1.0, 1.0e12, -1.0e12, 3.5, -2.25, 8.125]).unwrap();

        assert_eq!(stats.count(), 6);
        assert_eq!(stats.mean.to_bits(), 0x3ffb_aaa0_0000_0000);
        assert_eq!(stats.m2.to_bits(), 0x44fa_7843_79d9_9db4);
        assert_eq!(
            stats.population_variance().unwrap().to_bits(),
            0x44d1_a582_513b_be78
        );
        assert_eq!(
            stats.sample_variance().unwrap().to_bits(),
            0x44d5_2d02_c7e1_4af6
        );
    }

    #[test]
    fn online_stats_can_clear_and_reuse() {
        let mut stats = OnlineStats::default();
        stats.try_extend([1.0, 3.0]).unwrap();
        stats.clear();
        stats.try_push(10.0).unwrap();

        assert_eq!(stats.count(), 1);
        assert_eq!(stats.mean(), Some(10.0));
        assert_eq!(stats.sample_variance(), None);
    }

    #[test]
    fn online_stats_try_push_rejects_invalid_samples_atomically() {
        let mut stats = OnlineStats::try_from_iter([1.0, 3.0]).unwrap();
        let before = stats;

        assert_eq!(stats.try_push(f64::NAN), Err(StatisticsError::NanSample));
        assert_eq!(stats, before);
        assert_eq!(
            stats.try_push(f64::NEG_INFINITY),
            Err(StatisticsError::InfiniteSample)
        );
        assert_eq!(stats, before);
        stats.try_push(5.0).unwrap();
        assert_eq!(stats.count(), 3);
        assert_eq!(stats.mean(), Some(3.0));
        assert_eq!(stats.sample_variance(), Some(4.0));
    }

    #[test]
    fn online_stats_try_push_rejects_nonfinite_accumulator_atomically() {
        let mut stats = OnlineStats::new();
        stats.try_push(f64::MAX).unwrap();
        let before = stats;

        assert_eq!(
            stats.try_push(-f64::MAX),
            Err(StatisticsError::InfiniteMean)
        );
        assert_eq!(stats.count(), 1);
        assert_eq!(stats.mean(), Some(f64::MAX));
        assert_eq!(stats, before);
        stats.try_push(f64::MAX).unwrap();
        assert_eq!(stats.count(), 2);
        assert_eq!(stats.sample_variance(), Some(0.0));
    }

    #[test]
    fn online_stats_try_push_rejects_infinite_variance_accumulator_atomically() {
        let mut stats = OnlineStats::new();
        stats.try_push(f64::MAX).unwrap();
        let before = stats;

        assert_eq!(
            stats.try_push(0.0),
            Err(StatisticsError::InfiniteVarianceAccumulator)
        );
        assert_eq!(stats.count(), 1);
        assert_eq!(stats.mean(), Some(f64::MAX));
        assert_eq!(stats.sample_variance(), None);
        assert_eq!(stats, before);
    }

    #[test]
    fn online_stats_try_push_rejects_stale_nan_mean_atomically() {
        let mut stats = OnlineStats {
            count: 1,
            mean: f64::NAN,
            ..OnlineStats::new()
        };

        assert_eq!(stats.try_push(1.0), Err(StatisticsError::NanMean));
        assert_eq!(stats.count, 1);
        assert!(stats.mean.is_nan());
        assert_close(stats.m2, 0.0);
    }

    #[test]
    fn online_stats_try_push_rejects_stale_nan_variance_accumulator_atomically() {
        let mut stats = OnlineStats {
            count: 1,
            mean: 1.0,
            m2: f64::NAN,
            ..OnlineStats::new()
        };

        assert_eq!(
            stats.try_push(2.0),
            Err(StatisticsError::NanVarianceAccumulator)
        );
        assert_eq!(stats.count, 1);
        assert_close(stats.mean, 1.0);
        assert!(stats.m2.is_nan());
    }

    #[test]
    fn online_stats_try_extend_keeps_prior_successes() {
        let mut stats = OnlineStats::new();

        assert_eq!(
            stats.try_extend([1.0, 2.0, f64::NAN, 4.0]),
            Err(StatisticsError::NanSample)
        );
        assert_eq!(stats.count(), 2);
        assert_eq!(stats.mean(), Some(1.5));
    }

    #[test]
    fn online_stats_try_from_iter_validates_all_samples() {
        let stats = OnlineStats::try_from_iter([1.0, 3.0]).unwrap();
        assert_eq!(stats.count(), 2);
        assert_eq!(stats.mean(), Some(2.0));

        assert_eq!(
            OnlineStats::try_from_iter([1.0, f64::NAN, 3.0]),
            Err(StatisticsError::NanSample)
        );
    }

    #[test]
    fn binning_preserves_subnormal_block_differences() {
        // In units of the least positive subnormal, the two block means
        // are (0.75, 2.75) or (3, 5). For two blocks SE = |a - b| / 2.
        for units in [
            &[0, 0, 0, 3, 2, 3, 3, 3][..],
            &[1, 2, 3, 4, 3, 4, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5],
        ] {
            for sign in [-1.0, 1.0] {
                let bins = BinningAnalysis::try_from_iter(
                    units.iter().map(|&bits| sign * f64::from_bits(bits)),
                )
                .unwrap();
                let estimate = bins.coarsest_estimate().unwrap();
                assert_eq!(estimate.block_size(), units.len() / 2);
                assert_eq!(estimate.standard_error().unwrap().to_bits(), 1);
            }
        }
    }

    #[test]
    fn binning_preserves_tiny_deviations_around_a_common_offset() {
        // The two size-two means are offset/2 ± t/2. Their standard error
        // is exactly t/2 even though the variance is too small for f64.
        let t = 2.0_f64.powi(-600);
        for offset in [0.0, 2.0, -2.0, 2.0_f64.powi(500)] {
            let bins = BinningAnalysis::try_from_iter([offset, t, offset, -t]).unwrap();
            let estimate = bins.coarsest_estimate().unwrap();
            assert_eq!(estimate.block_size(), 2);
            assert_eq!(estimate.mean().to_bits(), (offset * 0.5).to_bits());
            assert_eq!(estimate.sample_variance(), Some(0.0));
            assert_eq!(estimate.standard_error(), Some(t * 0.5));
        }
    }

    #[test]
    fn repeated_blocks_preserve_their_mean_for_non_power_of_two_counts() {
        let bins = BinningAnalysis::try_from_iter([0.7; 6]).unwrap();
        let pairs = bins.coarsest_estimate().unwrap();
        assert_eq!(pairs.block_size(), 2);
        assert_eq!(pairs.block_count(), 3);
        assert_eq!(pairs.mean().to_bits(), 0.7_f64.to_bits());
        assert_eq!(pairs.sample_variance(), Some(0.0));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn block_difference_retains_count_bits_above_binary64_precision() {
        let block = BlockSum {
            high: 1.0,
            ..BlockSum::default()
        };
        let total = BlockSum {
            high: 2.0_f64.powi(53),
            ..BlockSum::default()
        };
        let difference = block.difference((1_usize << 53) + 1, &total);
        assert_eq!(difference.to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn block_difference_keeps_the_product_residue_across_the_count_split() {
        let block = BlockSum {
            high: 1.0_f64.next_up(),
            ..BlockSum::default()
        };
        // The exact product n * (1 + EPSILON) differs from the rounded
        // total n + 2^-26 by one EPSILON in both cases, with opposite signs.
        let split = 1_usize << 26;
        for (n, expected) in [(split - 1, -f64::EPSILON), (split + 1, f64::EPSILON)] {
            let total = BlockSum {
                high: count_as_f64(n) + 2.0_f64.powi(-26),
                ..BlockSum::default()
            };
            assert_eq!(block.difference(n, &total).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn multiple_blocks_preserve_variation_below_several_common_offsets() {
        let [a, b, c, d] = [224, 160, 96, 40].map(|e| 2.0_f64.powi(e));
        let samples = [1.0, -1.0, 1.0, -1.0]
            .into_iter()
            .flat_map(|x| [a, b, c, d, x, 0.0, 0.0, 0.0]);
        let bins = BinningAnalysis::try_from_iter(samples).unwrap();
        let estimate = bins.estimates().find(|e| e.block_size() == 8).unwrap();
        assert_eq!(estimate.block_count(), 4);
        // Four residuals of ±1/8 contribute 4/64 to the sum of squares.
        let variance = 4.0 / (64.0 * 3.0);
        assert_relative_eq!(estimate.sample_variance().unwrap(), variance);
        assert_relative_eq!(estimate.standard_error().unwrap(), (variance / 4.0).sqrt());
    }

    #[test]
    fn adjacent_block_residues_have_order_independent_variance() {
        let h = 2.0_f64.powi(112);
        let m = 2.0_f64.powi(56);
        // The two means differ by 8, but their midpoint is not representable
        // even as a high part plus a single binary64 remainder.
        for (a, b) in [(m, m.next_up()), (m.next_up(), m)] {
            let bins = BinningAnalysis::try_from_iter([h, a, h, b]).unwrap();
            let estimate = bins.coarsest_estimate().unwrap();
            assert_eq!(estimate.block_size(), 2);
            assert_eq!(estimate.sample_variance(), Some(32.0));
            assert_eq!(estimate.standard_error(), Some(4.0));
        }
    }

    #[test]
    fn block_comparison_preserves_separated_terms_until_subtraction() {
        let h = 2.0_f64.powi(112);
        let m = 2.0_f64.powi(56);
        for sign in [-1.0, 1.0] {
            // Each block contains H and M. Only the unit term changes.
            let samples = [h, sign, m, 0.0, h, -sign, m, 0.0];
            let bins = BinningAnalysis::try_from_iter(samples).unwrap();
            let estimate = bins.coarsest_estimate().unwrap();
            assert_eq!(estimate.block_size(), 4);
            assert_eq!(estimate.sample_variance(), Some(0.125));
            assert_eq!(estimate.standard_error(), Some(0.25));
        }
    }

    #[test]
    fn binning_keeps_the_low_sum_residue_when_high_parts_cancel() {
        // Both size-four means round to m/4. Their exact values differ
        // by 1/2, hence the sample variance is (1/2)^2 / 2 and SE is 1/4.
        let h = 2.0_f64.powi(112);
        let m = 2.0_f64.powi(56);
        let draws = [h, 1.0, -h, m, h, -1.0, -h, m];
        for samples in [draws, draws.map(|x| -x), [m, -h, 1.0, h, m, -h, -1.0, h]] {
            let bins = BinningAnalysis::try_from_iter(samples).unwrap();
            let estimate = bins.coarsest_estimate().unwrap();
            assert_eq!(estimate.block_size(), 4);
            assert_eq!(estimate.block_count(), 2);
            assert_eq!(estimate.sample_variance(), Some(0.125));
            assert_eq!(estimate.standard_error(), Some(0.25));
        }
    }

    #[test]
    fn binning_keeps_subnormal_remainders_through_cancellation() {
        // The two size-four means are ±3u/4. Their standard error rounds to u.
        let u = f64::from_bits(1);
        for sign in [-1.0, 1.0] {
            let values = [2.0, u, -2.0, 2.0 * u, -2.0, -u, 2.0, -2.0 * u].map(|x| sign * x);
            let mut bins = BinningAnalysis::try_from_iter(values[..3].iter().copied()).unwrap();
            let before = bins.clone();
            assert!(bins.try_push(f64::MAX).is_err());
            assert_eq!(bins, before);
            bins.try_extend(values[3..].iter().copied()).unwrap();
            assert_eq!(bins, BinningAnalysis::try_from_iter(values).unwrap());
            let estimate = bins.coarsest_estimate().unwrap();
            assert_eq!(estimate.block_size(), 4);
            assert_eq!(estimate.standard_error(), Some(u));
        }
    }

    #[test]
    fn binning_aligns_mixed_scales_in_either_order() {
        let tiny = f64::from_bits(1);
        for samples in [
            [tiny, tiny, 2.0, 2.0],
            [2.0, 2.0, tiny, tiny],
            [tiny, 2.0, 2.0, tiny],
        ] {
            let bins = BinningAnalysis::try_from_iter(samples).unwrap();
            for estimate in bins.estimates() {
                assert_eq!(estimate.mean().to_bits(), 1.0_f64.to_bits());
            }
            let expected = if samples[0].to_bits() == samples[1].to_bits() {
                1.0_f64
            } else {
                0.0
            };
            assert_eq!(bins.standard_error().unwrap().to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn binning_preserves_constant_subnormal_means_at_every_level() {
        for sample in [f64::from_bits(1), -f64::from_bits(1)] {
            for count in [2, 4, 8] {
                let bins =
                    BinningAnalysis::try_from_iter(std::iter::repeat_n(sample, count)).unwrap();
                assert_eq!(bins.count(), count);
                for estimate in bins.estimates() {
                    assert_eq!(estimate.mean().to_bits(), sample.to_bits());
                    assert_eq!(estimate.block_count(), count / estimate.block_size());
                }
            }
        }
    }

    #[test]
    fn binning_analysis_builds_power_of_two_levels() {
        let bins = BinningAnalysis::try_from_iter((1..=8).map(f64::from)).unwrap();
        let estimates: Vec<_> = bins.estimates().collect();

        assert_eq!(bins.count(), 8);
        assert_eq!(bins.mean(), Some(4.5));
        assert_eq!(estimates.len(), 4);
        assert_eq!(estimates[0].block_size(), 1);
        assert_eq!(estimates[0].block_count(), 8);
        assert_eq!(estimates[1].block_size(), 2);
        assert_eq!(estimates[1].block_count(), 4);
        assert_eq!(estimates[2].block_size(), 4);
        assert_eq!(estimates[2].block_count(), 2);
        assert_eq!(estimates[3].block_size(), 8);
        assert_eq!(estimates[3].block_count(), 1);
    }

    #[test]
    fn binning_analysis_reports_blocked_errors() {
        let bins = BinningAnalysis::try_from_iter((1..=8).map(f64::from)).unwrap();
        let estimates: Vec<_> = bins.estimates().collect();

        assert_close(estimates[0].sample_variance().unwrap(), 6.0);
        assert_close(
            estimates[0].standard_error().unwrap(),
            (6.0_f64 / 8.0).sqrt(),
        );
        assert_close(estimates[1].sample_variance().unwrap(), 20.0 / 3.0);
        assert_close(
            estimates[1].standard_error().unwrap(),
            (20.0_f64 / 12.0).sqrt(),
        );
        assert_close(estimates[2].sample_variance().unwrap(), 8.0);
        assert_close(estimates[2].standard_error().unwrap(), 2.0);
        assert_eq!(estimates[3].sample_variance(), None);
        assert_eq!(estimates[3].standard_error(), None);

        let coarsest = bins.coarsest_estimate().unwrap();
        assert_eq!(coarsest.block_size(), 4);
        assert_eq!(bins.standard_error(), Some(2.0));
    }

    #[test]
    fn binning_analysis_handles_partial_tail_blocks() {
        let bins = BinningAnalysis::try_from_iter((1..=5).map(f64::from)).unwrap();
        let estimates: Vec<_> = bins.estimates().collect();

        assert_eq!(bins.count(), 5);
        assert_eq!(estimates.len(), 3);
        assert_eq!(estimates[0].block_size(), 1);
        assert_eq!(estimates[0].block_count(), 5);
        assert_eq!(estimates[1].block_size(), 2);
        assert_eq!(estimates[1].block_count(), 2);
        assert_eq!(estimates[2].block_size(), 4);
        assert_eq!(estimates[2].block_count(), 1);
        assert_close(estimates[1].mean(), 2.5);
    }

    #[test]
    fn binning_analysis_can_clear_and_reuse() {
        let mut bins = BinningAnalysis::default();
        bins.try_extend([1.0, 2.0, 3.0, 4.0]).unwrap();
        bins.clear();
        bins.try_extend([10.0, 14.0]).unwrap();

        assert_eq!(bins.count(), 2);
        assert_eq!(bins.mean(), Some(12.0));
        assert_eq!(bins.estimates().count(), 2);
    }

    #[test]
    fn binning_analysis_try_push_rejects_invalid_samples_atomically() {
        // Three samples leave a pending block at each occupied level, so a
        // rejected sample must preserve both completed and pending statistics.
        let mut bins = BinningAnalysis::try_from_iter([1.0, 2.0, 3.0]).unwrap();
        let before = bins.clone();

        assert_eq!(bins.try_push(f64::NAN), Err(StatisticsError::NanSample));
        assert_eq!(bins, before);
        assert_eq!(
            bins.try_push(f64::INFINITY),
            Err(StatisticsError::InfiniteSample)
        );
        assert_eq!(bins, before);
        bins.try_push(4.0).unwrap();
        let estimates: Vec<_> = bins.estimates().collect();
        assert_eq!(bins.count(), 4);
        assert_eq!(bins.mean(), Some(2.5));
        assert_eq!(estimates.len(), 3);
        assert_eq!(estimates[1].block_count(), 2);
        assert_eq!(estimates[1].sample_variance(), Some(2.0));
        assert_eq!(estimates[2].block_size(), 4);
        assert_eq!(estimates[2].block_count(), 1);
        assert_eq!(estimates[2].mean().to_bits(), 2.5_f64.to_bits());
    }

    #[test]
    fn binning_analysis_try_push_rejects_nonfinite_accumulator_atomically() {
        let mut bins = BinningAnalysis::new();
        bins.try_push(f64::MAX).unwrap();
        let before = bins.clone();

        assert_eq!(bins.try_push(-f64::MAX), Err(StatisticsError::InfiniteMean));
        assert_eq!(bins.count(), 1);
        assert_eq!(bins.mean(), Some(f64::MAX));
        assert_eq!(bins.estimates().next().unwrap().block_count(), 1);
        assert_eq!(bins.staged_levels, []);
        assert_eq!(bins, before);
        bins.try_push(f64::MAX).unwrap();
        assert_eq!(bins.count(), 2);
        assert_eq!(bins.mean(), Some(f64::MAX));
        assert_eq!(
            bins.estimates().next().unwrap().sample_variance(),
            Some(0.0)
        );
    }

    #[test]
    fn binning_analysis_try_push_matches_try_from_iter_hierarchy() {
        let samples = (1..=9).map(f64::from);
        let mut fallible = BinningAnalysis::new();

        for sample in samples.clone() {
            fallible.try_push(sample).unwrap();
        }
        let from_iter = BinningAnalysis::try_from_iter(samples).unwrap();

        assert_eq!(fallible, from_iter);

        let estimates: Vec<_> = fallible.estimates().collect();
        assert_eq!(
            estimates
                .iter()
                .map(BinningEstimate::block_size)
                .collect::<Vec<_>>(),
            vec![1, 2, 4, 8]
        );
        assert_eq!(
            estimates
                .iter()
                .map(BinningEstimate::block_count)
                .collect::<Vec<_>>(),
            vec![9, 4, 2, 1]
        );
    }

    #[test]
    fn binning_analysis_try_extend_keeps_prior_successes() {
        let mut bins = BinningAnalysis::new();

        assert_eq!(
            bins.try_extend([1.0, 2.0, f64::NAN, 4.0]),
            Err(StatisticsError::NanSample)
        );
        assert_eq!(bins.count(), 2);
        assert_eq!(bins.mean(), Some(1.5));
    }

    #[test]
    fn binning_analysis_try_from_iter_validates_all_samples() {
        let bins = BinningAnalysis::try_from_iter([1.0, 2.0, 3.0, 4.0]).unwrap();
        let estimates: Vec<_> = bins.estimates().collect();

        assert_eq!(bins.count(), 4);
        assert_eq!(bins.mean(), Some(2.5));
        assert_eq!(estimates.len(), 3);
        assert_eq!(estimates[0].block_count(), 4);
        assert_eq!(estimates[1].block_count(), 2);
        assert_eq!(estimates[2].block_count(), 1);

        assert_eq!(
            BinningAnalysis::try_from_iter([1.0, f64::INFINITY, 3.0]),
            Err(StatisticsError::InfiniteSample)
        );
    }
}

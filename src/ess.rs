//! Multi-chain effective sample sizes and scalar Monte Carlo standard errors.
//!
//! These estimators follow the split-chain algorithm in `ArviZ` 0.22.0, with
//! explicit unavailable results in place of constant-data sentinels. Sampling
//! assumptions and numerical conventions are documented on [`EssEstimate`].

use std::{error::Error, fmt, time::Duration};

use statrs::function::beta::beta_reg;

use crate::{
    CombinedRhat, PooledRanks, SplitRhat, SplitRhatError,
    convergence::{RankedRhatInput, SplitRhatInput},
    numerics::{
        CompensatedSum, LAG_BATCH, compensated_sum, count_as_f64, lag_covariances,
        sum_with_roundoff,
    },
    ranks::adjacent_order_statistics,
};

/// Invalid input or an unavailable multi-chain ESS/MCSE estimate.
///
/// [`Self::Input`] and [`Self::InvalidProbability`] reject the request. Other
/// variants describe valid observations whose requested diagnostic is unavailable.
/// None is evidence of mixing; retain the reason alongside observable/chain IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MonteCarloError {
    /// Shared chain-count, shape, finite-draw, or supported-count rejection.
    Input(SplitRhatError),
    /// Quantile probabilities must be finite and strictly between zero and one.
    InvalidProbability,
    /// All retained observations are exactly equal, including signed-zero ties.
    ConstantSamples,
    /// Every retained half is constant, although half locations can differ.
    NoWithinChainVariation,
    /// A quantile's retained indicators are all zero or all one.
    DegenerateIndicator,
    /// Variation in a half was lost during scaled moment calculation.
    #[non_exhaustive]
    UnresolvedVariance {
        /// Position of the original chain in the supplied slice.
        chain_index: usize,
        /// Zero for the first half, one for the last half.
        half: usize,
    },
    /// A numerical result or beta-quantile calculation is unresolved/nonfinite.
    NumericalFailure,
    /// Quantile uncertainty bounds coincide after order-statistic selection.
    ///
    /// This can occur for tied/discrete draws or insufficient resolution. A
    /// collapsed interval does not establish zero Monte Carlo uncertainty.
    CollapsedQuantileInterval,
}

impl fmt::Display for MonteCarloError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => error.fmt(f),
            Self::InvalidProbability => {
                f.write_str("quantile probability must be finite and in (0, 1)")
            }
            Self::ConstantSamples => {
                f.write_str("ESS is unavailable for constant retained samples")
            }
            Self::NoWithinChainVariation => {
                f.write_str("ESS is unavailable without variation in any split half")
            }
            Self::DegenerateIndicator => {
                f.write_str("quantile ESS is unavailable for constant retained indicators")
            }
            Self::UnresolvedVariance { chain_index, half } => write!(
                f,
                "ESS variance is unresolved in chain {chain_index}, half {half}"
            ),
            Self::NumericalFailure => {
                f.write_str("ESS or MCSE arithmetic is numerically unresolved")
            }
            Self::CollapsedQuantileInterval => {
                f.write_str("quantile MCSE interval collapsed; uncertainty is unavailable")
            }
        }
    }
}

impl Error for MonteCarloError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Input(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SplitRhatError> for MonteCarloError {
    fn from(error: SplitRhatError) -> Self {
        Self::Input(error)
    }
}

/// Quantity whose split-chain effective sample size is being estimated.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum EssEstimator {
    /// Raw-scale scalar mean; requires finite population variance for interpretation.
    Mean,
    /// Pooled rank-normalized split draws; this is the bulk ESS estimator.
    Bulk,
    /// Indicators at the pooled type-7 quantile of all original draws.
    ///
    /// The probability is checked by [`EssEstimate::estimate`], and must be in
    /// `(0, 1)`. This is an indicator ESS, not ESS of a filtered tail subset.
    Quantile(f64),
}

/// Finite interior probability accepted before interpolation or beta arithmetic.
#[derive(Debug, Clone, Copy, PartialEq)]
struct QuantileProbability(f64);

impl QuantileProbability {
    const LOWER_TAIL: Self = Self(0.05);
    const UPPER_TAIL: Self = Self(0.95);

    fn parse(value: f64) -> Result<Self, MonteCarloError> {
        if !value.is_finite() || value <= 0.0 || value >= 1.0 {
            return Err(MonteCarloError::InvalidProbability);
        }
        Ok(Self(value))
    }
}

/// Preserve a requested estimator's probability proof through all internal paths.
#[derive(Debug, Clone, Copy, PartialEq)]
enum AcceptedEstimator {
    Mean,
    Bulk,
    Quantile(QuantileProbability),
}

impl TryFrom<EssEstimator> for AcceptedEstimator {
    type Error = MonteCarloError;

    fn try_from(estimator: EssEstimator) -> Result<Self, Self::Error> {
        match estimator {
            EssEstimator::Mean => Ok(Self::Mean),
            EssEstimator::Bulk => Ok(Self::Bulk),
            EssEstimator::Quantile(p) => QuantileProbability::parse(p).map(Self::Quantile),
        }
    }
}

impl AcceptedEstimator {
    const fn request(self) -> EssEstimator {
        match self {
            Self::Mean => EssEstimator::Mean,
            Self::Bulk => EssEstimator::Bulk,
            Self::Quantile(p) => EssEstimator::Quantile(p.0),
        }
    }
}

/// Positive finite multi-chain ESS and its estimator/sample metadata.
///
/// Supply `M >= 2` comparable, independently initialized post-warmup chains
/// of equal length `N >= 4`, with finite draws. Keep recording cadence,
/// units, observable, and warmup policy consistent; preserve repeated rejected
/// states. Scalar slices cannot verify these sampling assumptions. Every original
/// draw is checked, including odd middle draws omitted from split moments.
///
/// Each chain contributes first/last `floor(N/2)` halves, retaining a total of
/// `S = 2 * M * floor(N/2)` draws. Mean ESS uses raw
/// retained values; bulk ESS pools and rank-normalizes those values with the
/// same average-tie/normal-score conventions as [`crate::RankNormalizedSplitRhat`].
/// Quantile cutoffs use all original draws before splitting, with linear type-7
/// interpolation and `x <= cutoff` indicators. Endpoints are unsupported.
///
/// Biased within-half autocovariances (divisor `n`, at every lag) are combined
/// with unbiased half variances and between-half mean variation. Geyer's initial
/// positive/monotone sequence and the finite-lag boundary follow
/// [ArviZ 0.22.0](https://github.com/arviz-devs/arviz/blob/v0.22.0/arviz/stats/diagnostics.py#L623-L642).
/// The final tested pair contributes its even term once if the pair sum
/// is nonnegative or the even term is positive. Otherwise it contributes
/// zero. A retained even term can therefore be negative.
/// The estimated time is bounded below by `1/log10(S)`, so ESS can exceed `S`
/// but is capped at `S * log10(S)`. [`Self::is_regularized`] reports this cap.
/// This regularization differs from the existing single-chain mean ESS contract.
///
/// Constant individual halves are allowed, as required for sparse quantile
/// indicators. A constant retained pool or zero variation in every half remains
/// unavailable. Scaled centering and compensated sums avoid overflow; unresolved
/// variation and nonrepresentable final values return typed errors. There is no
/// absolute near-constant tolerance or constant-data passing sentinel: unlike
/// `ArviZ`'s raw ESS span-below-`1e-15` shortcut, changes of units preserve
/// computable variation here. Extreme-range results can intentionally differ.
///
/// Autocovariances are computed in small batches on demand. Only pairs
/// inspected by the reference stopping rule enter the estimate.
/// The lag calculation takes `O(S * K)` time for `K` inspected lags, up to
/// `floor(N/2)`. Bulk ESS first sorts the `S` retained draws in `O(S log S)`
/// time. Quantile ESS selects its cutoff from all `M * N` original draws in
/// linear time. Auxiliary storage is linear in the draw count. The retained pool
/// is bounded by `2^50` and the platform's rank workspace capacity.
/// Estimates require sufficiently long, stationary, reversible traces and
/// summable correlations. A finite output does not prove convergence, adequate
/// information, target correctness, or existence of population moments.
///
/// # Examples
///
/// ```
/// use markov_chain_monte_carlo::prelude::{EssEstimate, EssEstimator, MonteCarloError};
/// let a = [0., 1., 3., 2., 1., 0., 2., 3.];
/// let b = [2., 0., 1., 3., 0., 2., 3., 1.];
/// let ess = EssEstimate::estimate(&[&a, &b], EssEstimator::Bulk)?;
/// assert_eq!(ess.sample_count(), 16);
/// assert_eq!(ess.samples_per_split_chain(), 4);
/// assert!(ess.value() > 0.0);
/// # Ok::<(), MonteCarloError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct EssEstimate {
    value: f64,
    estimator: AcceptedEstimator,
    counts: SampleCounts,
    regularized: bool,
}

impl EssEstimate {
    /// Estimate a selected quantity without mutating or retaining input buffers.
    ///
    /// # Errors
    ///
    /// Quantile probability is checked first. [`MonteCarloError::Input`] then
    /// preserves the ordered checks on [`crate::RankNormalizedSplitRhat::estimate`].
    /// Constant pools, degenerate indicators, absent within-half variation,
    /// unresolved variances, and final arithmetic failures remain unavailable as
    /// documented on [`MonteCarloError`]. No missing estimate becomes a sentinel.
    pub fn estimate(chains: &[&[f64]], estimator: EssEstimator) -> Result<Self, MonteCarloError> {
        let estimator = AcceptedEstimator::try_from(estimator)?;
        let input = SplitRhatInput::parse(chains)?.ranked()?;
        estimate_input(&input, estimator)
    }

    /// Positive finite effective sample count.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.value
    }

    /// Estimator identity, including the probability for a quantile ESS.
    #[must_use]
    pub const fn estimator(self) -> EssEstimator {
        self.estimator.request()
    }

    /// Total retained draws used by split autocovariances and ESS/S.
    #[must_use]
    pub const fn sample_count(self) -> usize {
        self.counts.retained
    }

    /// Total original draws, including omitted odd middle draws.
    #[must_use]
    pub const fn original_sample_count(self) -> usize {
        self.counts.chains * self.counts.length
    }

    /// Original chain count, before splitting.
    #[must_use]
    pub const fn chain_count(self) -> usize {
        self.counts.chains
    }

    /// Original draws per chain.
    #[must_use]
    pub const fn samples_per_chain(self) -> usize {
        self.counts.length
    }

    /// Retained draws per split half.
    #[must_use]
    pub const fn samples_per_split_chain(self) -> usize {
        self.counts.length / 2
    }

    /// ESS/S, using the actual retained count; may exceed one.
    #[must_use]
    pub fn relative(self) -> f64 {
        self.value / count_as_f64(self.sample_count())
    }

    /// Whether the reference antithetic time bound changed the estimate.
    #[must_use]
    pub const fn is_regularized(self) -> bool {
        self.regularized
    }

    /// ESS per measured workload second, with explicit timing availability.
    ///
    /// # Errors
    ///
    /// Rejects missing timing or original chain/count mismatches. The timing
    /// constructor rejects zero duration. Callers must measure the same workload;
    /// matching counts cannot prove trace identity. Parallel runs use actual wall
    /// time, not summed chain durations, and prefixes need their own timing.
    pub fn per_second(
        self,
        timing: Option<&DiagnosticTiming>,
    ) -> Result<f64, DiagnosticTimingError> {
        Ok(self.value / self.counts.elapsed(timing)?.as_secs_f64())
    }
}

/// Both 0.05/0.95 quantile ESS components and their available minimum.
///
/// Input failures reject the report. Valid draws preserve each component's
/// success or typed unavailability independently. The minimum is available only
/// when both succeed; it never discards a degenerate tail component.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct TailEss {
    lower: Result<EssEstimate, MonteCarloError>,
    upper: Result<EssEstimate, MonteCarloError>,
    counts: SampleCounts,
}

impl TailEss {
    /// Estimate both tail components with the input conventions of [`EssEstimate`].
    ///
    /// # Errors
    ///
    /// Returns [`MonteCarloError::Input`] for invalid shape/values/counts. Component
    /// failures remain in [`Self::lower`] and [`Self::upper`] on a successful report.
    ///
    /// # Examples
    ///
    /// ```
    /// use markov_chain_monte_carlo::{TailEss, MonteCarloError};
    /// let counts = [0., 1., 0., 1., 0., 1., 0., 1.];
    /// let tail = TailEss::estimate(&[&counts, &counts])?;
    /// assert!(tail.lower().is_ok());
    /// assert_eq!(tail.upper(), Err(MonteCarloError::DegenerateIndicator));
    /// assert_eq!(tail.value(), None);
    /// # Ok::<(), MonteCarloError>(())
    /// ```
    pub fn estimate(chains: &[&[f64]]) -> Result<Self, MonteCarloError> {
        let input = SplitRhatInput::parse(chains)?.ranked()?;
        let (lower_cutoff, upper_cutoff) = {
            let mut draws = input.original_draws();
            (
                quantile(&mut draws, QuantileProbability::LOWER_TAIL),
                quantile(&mut draws, QuantileProbability::UPPER_TAIL),
            )
        };
        Ok(Self {
            lower: estimate_quantile(&input, QuantileProbability::LOWER_TAIL, lower_cutoff),
            upper: estimate_quantile(&input, QuantileProbability::UPPER_TAIL, upper_cutoff),
            counts: SampleCounts::from_input(&input),
        })
    }

    /// The 0.05 indicator ESS or its unavailable reason.
    ///
    /// # Errors
    ///
    /// Preserves the component errors documented on [`EssEstimate::estimate`].
    pub const fn lower(self) -> Result<EssEstimate, MonteCarloError> {
        self.lower
    }

    /// The 0.95 indicator ESS or its unavailable reason.
    ///
    /// # Errors
    ///
    /// Preserves the component errors documented on [`EssEstimate::estimate`].
    pub const fn upper(self) -> Result<EssEstimate, MonteCarloError> {
        self.upper
    }

    /// Borrow the smaller successful component; absent if either failed.
    #[must_use]
    pub fn minimum(&self) -> Option<&EssEstimate> {
        let lower = self.lower.as_ref().ok()?;
        let upper = self.upper.as_ref().ok()?;
        Some(if lower.value <= upper.value {
            lower
        } else {
            upper
        })
    }

    /// Minimum effective sample count, available only with both components.
    #[must_use]
    pub fn value(&self) -> Option<f64> {
        self.minimum().map(|ess| ess.value)
    }

    /// Total retained draws, including when components are unavailable.
    #[must_use]
    pub const fn sample_count(self) -> usize {
        self.counts.retained
    }

    /// Total original draws, including omitted odd middle draws.
    #[must_use]
    pub const fn original_sample_count(self) -> usize {
        self.counts.chains * self.counts.length
    }

    /// Original chain count, including when components are unavailable.
    #[must_use]
    pub const fn chain_count(self) -> usize {
        self.counts.chains
    }

    /// Original draws per chain, including any odd middle draw.
    #[must_use]
    pub const fn samples_per_chain(self) -> usize {
        self.counts.length
    }

    /// Retained draws per split half, including when components are unavailable.
    #[must_use]
    pub const fn samples_per_split_chain(self) -> usize {
        self.counts.length / 2
    }

    /// Tail ESS/S when both components are available.
    #[must_use]
    pub fn relative(&self) -> Option<f64> {
        self.minimum().map(|ess| ess.relative())
    }

    /// Available tail ESS per measured second, under [`EssEstimate::per_second`]'s contract.
    ///
    /// # Errors
    ///
    /// Rejects missing/mismatched timing even if a component is unavailable.
    pub fn per_second(
        &self,
        timing: Option<&DiagnosticTiming>,
    ) -> Result<Option<f64>, DiagnosticTimingError> {
        let seconds = self.counts.elapsed(timing)?.as_secs_f64();
        Ok(self.value().map(|value| value / seconds))
    }
}

/// Mean Monte Carlo standard error in the observable's original units.
///
/// Computes pooled sample standard deviation of **all original draws** (variance
/// divisor `T-1`), divided by the square root of raw-scale split mean ESS,
/// matching `ArviZ`'s `mcse(mean)`.
/// An odd middle draw therefore contributes to the variance but not ESS moments;
/// [`Self::effective_sample_size`] exposes both original and retained counts.
/// Finite population mean/variance and the sampling assumptions on [`EssEstimate`]
/// are necessary for interpretation. Finite output for heavy tails does not
/// establish existence of those moments. This is distinct from posterior spread
/// and from [`crate::BinningAnalysis`]'s blocked mean-error estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct MeanMcse {
    value: f64,
    ess: EssEstimate,
}

impl MeanMcse {
    /// Estimate original-unit mean error from borrowed comparable chains.
    ///
    /// # Errors
    ///
    /// Preserves raw mean ESS errors. [`MonteCarloError::NumericalFailure`] also
    /// rejects a nonpositive or nonfinite final error; no zero uncertainty is invented.
    ///
    /// # Examples
    ///
    /// ```
    /// use markov_chain_monte_carlo::{MeanMcse, MonteCarloError};
    /// let a = [0., 1., 3., 2., 1., 0., 2., 3.];
    /// let b = [2., 0., 1., 3., 0., 2., 3., 1.];
    /// let error = MeanMcse::estimate(&[&a, &b])?;
    /// assert!(error.value() > 0.0);
    /// assert_eq!(error.effective_sample_size().original_sample_count(), 16);
    /// # Ok::<(), MonteCarloError>(())
    /// ```
    pub fn estimate(chains: &[&[f64]]) -> Result<Self, MonteCarloError> {
        let input = SplitRhatInput::parse(chains)?.ranked()?;
        let ess = estimate_input(&input, AcceptedEstimator::Mean)?;
        Self::from_ess(&input, ess)
    }

    fn from_ess(input: &RankedRhatInput<'_>, ess: EssEstimate) -> Result<Self, MonteCarloError> {
        let mut normalized = input.original_draws();
        let scaled = ScaledSamples::new(&normalized)?;
        let anchor = normalized[0];
        for value in &mut normalized {
            *value = scaled.difference(*value, anchor) / scaled.scale;
        }
        let mean = compensated_sum(normalized.iter().copied()) / count_as_f64(normalized.len());
        let variance = compensated_sum(normalized.iter().map(|&x| (x - mean).powi(2)))
            / count_as_f64(normalized.len() - 1);
        let factor = if scaled.halve { 2.0 } else { 1.0 };
        let value = scaled.scale * (factor * (variance / ess.value).sqrt());
        positive(value)?;
        Ok(Self { value, ess })
    }

    /// Positive finite mean MCSE in original observable units.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.value
    }

    /// Borrow the raw-scale mean ESS and its sample metadata.
    #[must_use]
    pub const fn effective_sample_size(&self) -> &EssEstimate {
        &self.ess
    }
}

/// Quantile MCSE using the beta/order-statistic method of Vehtari et al. (2021).
///
/// Uses indicator ESS at `p` and beta probabilities `0.1586553`/`0.8413447`
/// with shapes `ESS*p+1` and `ESS*(1-p)+1`. Selects original pooled order
/// statistics at `max(floor(T*a_low),1)` and `min(ceil(T*a_high),T)` (one based),
/// where `T` includes all original draws, including odd middle draws, and
/// `a_low`/`a_high` are the beta quantiles at those probabilities. Returns half
/// their separation, following `ArviZ` 0.22.0's conventions.
/// [`Self::interval`] exposes the selected bounds; they are
/// an approximate central uncertainty interval, not posterior spread or a
/// simultaneous coverage guarantee. [`Self::quantile`] uses linear type 7.
///
/// Tied/count observations can collapse the bounds despite varying indicators;
/// that condition is unavailable, never zero MCSE. Discrete quantiles lack the
/// usual continuous-density interpretation; callers must assess that limitation.
/// Beta inversion uses bounded bisection of statrs' regularized beta function,
/// with a checked finite CDF residual rather than unbounded Newton iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct QuantileMcse {
    value: f64,
    quantile: f64,
    interval: [f64; 2],
    ess: EssEstimate,
}

impl QuantileMcse {
    /// Estimate quantile uncertainty for a finite probability in `(0, 1)`.
    ///
    /// # Errors
    ///
    /// Preserves quantile ESS/input errors. Unresolved beta inversion or final
    /// arithmetic returns [`MonteCarloError::NumericalFailure`]; coinciding bounds
    /// return [`MonteCarloError::CollapsedQuantileInterval`].
    ///
    /// # Examples
    ///
    /// ```
    /// use markov_chain_monte_carlo::{QuantileMcse, MonteCarloError};
    /// let a = [0., 1., 3., 2., 1., 0., 2., 3.];
    /// let b = [2., 0., 1., 3., 0., 2., 3., 1.];
    /// let median_error = QuantileMcse::estimate(&[&a, &b], 0.5)?;
    /// assert_eq!(median_error.quantile(), 1.5);
    /// assert!(median_error.value() > 0.0);
    /// # Ok::<(), MonteCarloError>(())
    /// ```
    pub fn estimate(chains: &[&[f64]], probability: f64) -> Result<Self, MonteCarloError> {
        let probability = QuantileProbability::parse(probability)?;
        let input = SplitRhatInput::parse(chains)?.ranked()?;
        let mut draws = input.original_draws();
        let cutoff = quantile(&mut draws, probability);
        let ess = estimate_quantile(&input, probability, cutoff)?;
        Self::from_ess(probability, cutoff, ess, draws.len(), |i| {
            *draws.select_nth_unstable_by(i, f64::total_cmp).1
        })
    }

    fn from_ess(
        probability: QuantileProbability,
        cutoff: f64,
        ess: EssEstimate,
        count: usize,
        mut order_statistic: impl FnMut(usize) -> f64,
    ) -> Result<Self, MonteCarloError> {
        let a = ess.value.mul_add(probability.0, 1.0);
        let b = ess.value.mul_add(1.0 - probability.0, 1.0);
        let lower_probability = beta_quantile(a, b, 0.158_655_3)?;
        let upper_probability = beta_quantile(a, b, 0.841_344_7)?;
        let size = count_as_f64(count);
        let i = order_index((lower_probability * size).floor().max(1.0) - 1.0);
        let j = order_index((upper_probability * size).ceil().min(size) - 1.0);
        let lower = order_statistic(i);
        let upper = order_statistic(j);
        if lower >= upper {
            return Err(MonteCarloError::CollapsedQuantileInterval);
        }
        let difference = upper - lower;
        let value = if difference.is_finite() {
            difference * 0.5
        } else {
            lower.mul_add(-0.5, upper * 0.5)
        };
        positive(value)?;
        Ok(Self {
            value,
            quantile: cutoff,
            interval: [lower, upper],
            ess,
        })
    }

    /// Positive finite quantile MCSE in original observable units.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.value
    }

    /// Pooled original-draw type-7 quantile at the requested probability.
    #[must_use]
    pub const fn quantile(self) -> f64 {
        self.quantile
    }

    /// Selected lower/upper original-unit uncertainty bounds.
    #[must_use]
    pub const fn interval(self) -> [f64; 2] {
        self.interval
    }

    /// Borrow the indicator ESS, probability identity, and retained/original counts.
    #[must_use]
    pub const fn effective_sample_size(&self) -> &EssEstimate {
        &self.ess
    }
}

/// Shared multi-chain diagnostics for one observable and one set of draws.
///
/// Use this when reporting several diagnostics together. Construction validates
/// the borrowed chains once and keeps an indexed ordering of all original draws.
/// Rank-normalized R-hat and bulk ESS share scores after splitting. Plot ranks,
/// the folding median, quantile cutoffs and MCSE bounds use the original pool,
/// including any middle draw omitted from an odd-length chain.
///
/// Construction computes both rank-based R-hat components and the mean, bulk
/// and tail ESS results. Individual failures are independent. Classical R-hat,
/// plot ranks, mean MCSE and requested quantiles are computed on demand. For
/// one metric the standalone estimator avoids computing unrelated results.
///
/// The report borrows the draws and retains linear additional storage.
/// Each returned estimate is owned. See [`EssEstimate`] and [`CombinedRhat`]
/// for assumptions about comparable post-warmup chains and interpretation.
///
/// # Examples
///
/// ```
/// use markov_chain_monte_carlo::MultiChainDiagnostics;
/// let a = [0., 1., 3., 2., 1., 0., 2., 3.];
/// let b = [2., 0., 1., 3., 0., 2., 3., 1.];
/// let chains: [&[f64]; 2] = [&a, &b];
/// let report = MultiChainDiagnostics::new(&chains)?;
/// let median = report.quantile(0.5)?;
/// assert_eq!(median.mcse()?.quantile(), 1.5);
/// assert_eq!(report.mean_ess()?, *report.mean_mcse()?.effective_sample_size());
/// assert!(report.bulk_ess()?.value() > 0.0);
/// # Ok::<(), markov_chain_monte_carlo::MonteCarloError>(())
/// ```
#[derive(Debug)]
#[must_use]
pub struct MultiChainDiagnostics<'a> {
    input: RankedRhatInput<'a>,
    sorted: Vec<(usize, f64)>,
    combined: CombinedRhat,
    bulk: Result<EssEstimate, MonteCarloError>,
    mean: Result<EssEstimate, MonteCarloError>,
    tail: TailEss,
}

impl<'a> MultiChainDiagnostics<'a> {
    /// Estimate the rank components, mean ESS, bulk ESS and both tail components together.
    ///
    /// # Errors
    /// Applies the input checks of [`CombinedRhat::estimate`]. The indexed
    /// rank limit also applies to the full original pool for plot ranks.
    pub fn new(chains: &'a [&'a [f64]]) -> Result<Self, SplitRhatError> {
        let input = SplitRhatInput::parse(chains)?.ranked()?;
        let sorted = input.ordered_originals()?;
        let (combined, mut scores) = CombinedRhat::with_scores(&input, &sorted);
        let bulk = estimate_values(&mut scores, &input, AcceptedEstimator::Bulk);
        drop(scores);
        let mean = estimate_input(&input, AcceptedEstimator::Mean);
        let indicator = |p| estimate_quantile(&input, p, sorted_quantile(&sorted, p));
        let tail = TailEss {
            lower: indicator(QuantileProbability::LOWER_TAIL),
            upper: indicator(QuantileProbability::UPPER_TAIL),
            counts: SampleCounts::from_input(&input),
        };
        Ok(Self {
            input,
            sorted,
            combined,
            bulk,
            mean,
            tail,
        })
    }

    /// Build plot ranks for all original draws, including any odd middle draws.
    pub fn pooled_ranks(&self) -> PooledRanks {
        PooledRanks::from_ordered(self.input.chains(), &self.sorted)
    }

    /// Return both rank-based components, including their individual failures.
    pub const fn combined_rhat(&self) -> CombinedRhat {
        self.combined
    }

    /// Estimate classical split R-hat on the raw values.
    ///
    /// # Errors
    /// Preserves the component errors of [`SplitRhat::estimate`].
    pub fn split_rhat(&self) -> Result<SplitRhat, SplitRhatError> {
        self.input.classical()
    }

    /// Return the raw-scale ESS.
    ///
    /// # Errors
    /// Preserves the errors of [`EssEstimate::estimate`] for [`EssEstimator::Mean`].
    pub const fn mean_ess(&self) -> Result<EssEstimate, MonteCarloError> {
        self.mean
    }

    /// Return the ESS computed from the same normal scores as rank-normalized R-hat.
    ///
    /// # Errors
    /// Preserves the errors of [`EssEstimate::estimate`] for [`EssEstimator::Bulk`].
    pub const fn bulk_ess(&self) -> Result<EssEstimate, MonteCarloError> {
        self.bulk
    }

    /// Return the lower and upper indicator ESS components.
    pub const fn tail_ess(&self) -> TailEss {
        self.tail
    }

    /// Estimate the mean MCSE using the stored mean ESS and all original draws.
    ///
    /// # Errors
    /// Preserves the errors of [`MeanMcse::estimate`].
    pub fn mean_mcse(&self) -> Result<MeanMcse, MonteCarloError> {
        MeanMcse::from_ess(&self.input, self.mean?)
    }

    /// Estimate quantile ESS and its MCSE, reusing either tail ESS when applicable.
    ///
    /// # Errors
    /// Returns the error from quantile ESS for invalid probabilities or unavailable
    /// indicators. A failure specific to MCSE remains in [`QuantileDiagnostics::mcse`].
    pub fn quantile(&self, probability: f64) -> Result<QuantileDiagnostics, MonteCarloError> {
        let p = QuantileProbability::parse(probability)?;
        let cutoff = sorted_quantile(&self.sorted, p);
        let ess = if p == QuantileProbability::LOWER_TAIL {
            self.tail.lower()
        } else if p == QuantileProbability::UPPER_TAIL {
            self.tail.upper()
        } else {
            estimate_quantile(&self.input, p, cutoff)
        }?;
        let mcse = QuantileMcse::from_ess(p, cutoff, ess, self.sorted.len(), |i| self.sorted[i].1);
        Ok(QuantileDiagnostics { ess, mcse })
    }
}

/// Quantile indicator ESS and its independently available MCSE.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct QuantileDiagnostics {
    ess: EssEstimate,
    mcse: Result<QuantileMcse, MonteCarloError>,
}

impl QuantileDiagnostics {
    /// Return the indicator ESS even if the uncertainty interval collapsed.
    pub const fn ess(self) -> EssEstimate {
        self.ess
    }

    /// Return uncertainty in the original units.
    ///
    /// # Errors
    /// Preserves interval and numerical errors from [`QuantileMcse::estimate`].
    pub const fn mcse(self) -> Result<QuantileMcse, MonteCarloError> {
        self.mcse
    }
}

fn sorted_quantile(draws: &[(usize, f64)], p: QuantileProbability) -> f64 {
    quantile_from_order(draws.len(), p, |i| {
        (draws[i].1, draws[(i + 1).min(draws.len() - 1)].1)
    })
}

/// Timing request rejected before calculating an ESS rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DiagnosticTimingError {
    /// No timing was supplied for the analyzed workload.
    MissingTiming,
    /// The measured clock could not resolve a positive duration.
    ZeroDuration,
    /// A timing declaration needs positive chain and original draw counts.
    InvalidCounts,
    /// Timing and estimator declare different original workloads.
    #[non_exhaustive]
    CountMismatch {
        /// Estimator's original chain count.
        expected_chains: usize,
        /// Estimator's original length per chain.
        expected_samples_per_chain: usize,
        /// Timing declaration's original chain count.
        actual_chains: usize,
        /// Timing declaration's original length per chain.
        actual_samples_per_chain: usize,
    },
}

impl fmt::Display for DiagnosticTimingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingTiming => f.write_str("ESS rate requires timing of the analyzed workload"),
            Self::ZeroDuration => f.write_str("ESS rate requires a nonzero duration"),
            Self::InvalidCounts => f.write_str("timed chain and draw counts must be positive"),
            Self::CountMismatch {
                expected_chains,
                expected_samples_per_chain,
                actual_chains,
                actual_samples_per_chain,
            } => write!(
                f,
                "timing covers {actual_chains} chains of {actual_samples_per_chain} draws; estimator uses {expected_chains} chains of {expected_samples_per_chain} draws"
            ),
        }
    }
}

impl Error for DiagnosticTimingError {}

/// Positive measured duration with declared original production chain/draw counts.
///
/// This type checks declared counts, not trace identity or timing provenance.
/// Measure the analyzed production workload, excluding unrelated warmup/analysis.
/// Parallel workloads use wall time, not summed chain times; record timing scope
/// in exported evidence. Do not reuse whole-run time for an untimed prefix.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
/// use markov_chain_monte_carlo::{DiagnosticTiming, EssEstimate, EssEstimator};
/// let a = [0., 1., 3., 2., 1., 0., 2., 3.];
/// let b = [2., 0., 1., 3., 0., 2., 3., 1.];
/// let ess = EssEstimate::estimate(&[&a, &b], EssEstimator::Mean)?;
/// // Illustrative caller-supplied measurement of those two production chains.
/// let measured_wall_time = Duration::from_secs(2);
/// let rate = DiagnosticTiming::try_new(measured_wall_time, 2, 8)
///     .and_then(|timing| ess.per_second(Some(&timing)));
/// assert_eq!(rate, Ok(ess.value() / 2.0));
/// assert!(ess.per_second(None).is_err());
/// # Ok::<(), markov_chain_monte_carlo::MonteCarloError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagnosticTiming {
    elapsed: Duration,
    chains: usize,
    length: usize,
}

impl DiagnosticTiming {
    /// Accept a measured duration and positive original workload counts.
    ///
    /// # Errors
    ///
    /// Rejects zero duration before zero chain/draw counts.
    pub const fn try_new(
        elapsed: Duration,
        chain_count: usize,
        samples_per_chain: usize,
    ) -> Result<Self, DiagnosticTimingError> {
        if elapsed.is_zero() {
            return Err(DiagnosticTimingError::ZeroDuration);
        }
        if chain_count == 0 || samples_per_chain == 0 {
            return Err(DiagnosticTimingError::InvalidCounts);
        }
        Ok(Self {
            elapsed,
            chains: chain_count,
            length: samples_per_chain,
        })
    }

    /// Declared measured workload wall time.
    #[must_use]
    pub const fn elapsed(self) -> Duration {
        self.elapsed
    }

    /// Declared original chain count.
    #[must_use]
    pub const fn chain_count(self) -> usize {
        self.chains
    }

    /// Declared original production draws per chain.
    #[must_use]
    pub const fn samples_per_chain(self) -> usize {
        self.length
    }
}

/// Checked original and retained counts shared by ESS and timing comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SampleCounts {
    chains: usize,
    length: usize,
    retained: usize,
}

impl SampleCounts {
    const fn from_input(input: &RankedRhatInput<'_>) -> Self {
        Self {
            chains: input.chains().len(),
            length: input.samples_per_chain(),
            retained: input.retained_count(),
        }
    }

    fn elapsed(self, timing: Option<&DiagnosticTiming>) -> Result<Duration, DiagnosticTimingError> {
        let timing = timing.ok_or(DiagnosticTimingError::MissingTiming)?;
        if self.chains != timing.chains || self.length != timing.length {
            return Err(DiagnosticTimingError::CountMismatch {
                expected_chains: self.chains,
                expected_samples_per_chain: self.length,
                actual_chains: timing.chains,
                actual_samples_per_chain: timing.length,
            });
        }
        Ok(timing.elapsed)
    }
}

/// Original-chain/first-half/last-half order, matching shared pooled ranking.
fn retained<'a>(input: &'a RankedRhatInput<'_>) -> impl Iterator<Item = f64> + 'a {
    let n = input.samples_per_chain() / 2;
    input
        .chains()
        .iter()
        .flat_map(move |chain| chain[..n].iter().chain(&chain[chain.len() - n..]))
        .copied()
}

/// Estimate only after the shared parser has established storage/count bounds.
fn estimate_input(
    input: &RankedRhatInput<'_>,
    estimator: AcceptedEstimator,
) -> Result<EssEstimate, MonteCarloError> {
    match estimator {
        AcceptedEstimator::Mean => {
            estimate_values(&mut retained(input).collect::<Vec<_>>(), input, estimator)
        }
        AcceptedEstimator::Bulk => estimate_values(&mut input.normal_scores(), input, estimator),
        AcceptedEstimator::Quantile(p) => {
            let cutoff = quantile(&mut input.original_draws(), p);
            estimate_quantile(input, p, cutoff)
        }
    }
}

/// Indicators retain sparse constant halves, but reject an entirely constant pool.
#[expect(
    clippy::float_cmp,
    reason = "indicators are exactly represented zeros/ones"
)]
fn estimate_quantile(
    input: &RankedRhatInput<'_>,
    p: QuantileProbability,
    cutoff: f64,
) -> Result<EssEstimate, MonteCarloError> {
    let mut indicators: Vec<_> = retained(input).map(|x| f64::from(x <= cutoff)).collect();
    if indicators.iter().all(|&x| x == indicators[0]) {
        return Err(MonteCarloError::DegenerateIndicator);
    }
    estimate_values(&mut indicators, input, AcceptedEstimator::Quantile(p))
}

/// Common shifted scaling; physical units are restored only for mean MCSE.
struct ScaledSamples {
    scale: f64,
    halve: bool,
}

impl ScaledSamples {
    /// Choose one difference scale for a nonempty, finite, accepted sample pool.
    ///
    /// Halve every sample when the full range would overflow. Sharing this
    /// choice and scale across halves preserves their relative locations and
    /// variances; mean MCSE restores physical units with the scale and a factor
    /// of two when halving was needed.
    fn new(values: &[f64]) -> Result<Self, MonteCarloError> {
        let origin = values[0];
        let (low, high) = values
            .iter()
            .fold((origin, origin), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let halve = !(high - low).is_finite();
        let difference = |x: f64| {
            if halve {
                origin.mul_add(-0.5, x * 0.5)
            } else {
                x - origin
            }
        };
        // The anchored difference is monotone, including the overflow-safe
        // halved form, so an endpoint realizes the greatest absolute value.
        let scale = difference(low).abs().max(difference(high).abs());
        if scale == 0.0 {
            return Err(MonteCarloError::ConstantSamples);
        }
        positive(scale)?;
        Ok(Self { scale, halve })
    }

    /// Subtract a local anchor using the pool's common halving convention.
    /// Both values must belong to the accepted pool; callers divide by `scale`.
    fn difference(&self, value: f64, anchor: f64) -> f64 {
        if self.halve {
            anchor.mul_add(-0.5, value * 0.5)
        } else {
            value - anchor
        }
    }
}

/// Add biased covariances for one split chain, retaining the per-chain
/// division before the compensated sum across halves. Return the first
/// covariance so the initial batch also supplies the variance check.
fn add_covariances(
    totals: &mut [CompensatedSum; LAG_BATCH],
    half: &[f64],
    first_lag: usize,
) -> f64 {
    let n = count_as_f64(half.len());
    let values = lag_covariances::<LAG_BATCH>(half, first_lag).map(|s| s / n);
    for (total, value) in totals.iter_mut().zip(values) {
        total.add(value);
    }
    values[0]
}

/// Apply the split-chain initial positive and monotone sequence rules.
fn split_time(n: usize, mut rho: impl FnMut(usize) -> f64) -> f64 {
    // A pair only enters the monotone sequence once we know there is a
    // successor. Test the raw pair for truncation before limiting its sum.
    let mut sum = CompensatedSum::default();
    let mut previous = f64::INFINITY;
    let mut even = 1.0;
    let mut odd = rho(1);
    let mut t = 1;
    while t < n.saturating_sub(3) && even + odd > 0.0 {
        if even + odd > previous {
            even = previous * 0.5;
            odd = even;
        }
        previous = even + odd;
        sum.add(even);
        sum.add(odd);
        even = rho(t + 1);
        odd = rho(t + 2);
        t += 2;
    }
    // The final pair contributes at most its even term. Preserve a negative
    // even term if the pair sum is nonnegative at the finite-lag boundary.
    let last = if even + odd >= 0.0 || even > 0.0 {
        even
    } else {
        0.0
    };
    sum.total().mul_add(2.0, -1.0) + last
}

/// Direct biased autocovariances on centered halves, with between-half information.
#[expect(
    clippy::float_cmp,
    reason = "detect represented constancy before variance arithmetic"
)]
fn estimate_values(
    values: &mut [f64],
    input: &RankedRhatInput<'_>,
    estimator: AcceptedEstimator,
) -> Result<EssEstimate, MonteCarloError> {
    let scaling = ScaledSamples::new(values)?;
    let n = input.samples_per_chain() / 2;
    let n_float = count_as_f64(n);
    // Each caller supplies disposable scratch. Retain the pooled origin before centering.
    let origin = values[0];
    let mut means = Vec::with_capacity(2 * input.chains().len());
    let mut batch = [CompensatedSum::default(); LAG_BATCH];
    for (index, half) in values.chunks_exact_mut(n).enumerate() {
        let anchor = half[0];
        let mut varies = false;
        let mut sum = CompensatedSum::default();
        for x in &mut *half {
            varies |= *x != anchor;
            *x = scaling.difference(*x, anchor) / scaling.scale;
            sum.add(*x);
        }
        let mean = sum.total() / n_float;
        for x in &mut *half {
            *x -= mean;
        }
        let variance = if n < LAG_BATCH {
            let variance = compensated_sum(half.iter().map(|x| x * x)) / n_float;
            batch[0].add(variance);
            variance
        } else {
            add_covariances(&mut batch, half, 0)
        };
        if !variance.is_finite() || (variance <= 0.0 && varies) {
            return Err(MonteCarloError::UnresolvedVariance {
                chain_index: index / 2,
                half: index % 2,
            });
        }
        means.push(scaling.difference(anchor, origin) / scaling.scale + mean);
    }
    let m = count_as_f64(means.len());
    let variance_sum = batch[0].total();
    if variance_sum <= 0.0 {
        return Err(MonteCarloError::NoWithinChainVariation);
    }
    let biased_within = variance_sum / m;
    positive(biased_within)?;
    let within = biased_within * n_float / (n_float - 1.0);
    let grand_mean = compensated_sum(means.iter().copied()) / m;
    let between = compensated_sum(means.iter().map(|&x| (x - grand_mean).powi(2))) / (m - 1.0);
    let marginal = biased_within + between;
    positive(marginal)?;

    // Short halves use scalar sums. Otherwise the variance pass already
    // filled the first batch, and we only refill it for requested pairs.
    let mut start = 0;
    let rho = |lag: usize| {
        let covariance = if n < LAG_BATCH {
            compensated_sum(values.chunks_exact(n).map(|half| {
                compensated_sum(half.iter().zip(&half[lag..]).map(|(a, b)| a * b)) / n_float
            })) / m
        } else {
            if !(start..start + LAG_BATCH).contains(&lag) {
                start = lag;
                batch.fill(CompensatedSum::default());
                for half in values.chunks_exact(n) {
                    add_covariances(&mut batch, half, lag);
                }
            }
            batch[lag - start].total() / m
        };
        1.0 - (within - covariance) / marginal
    };

    let time = split_time(n, rho);
    if !time.is_finite() {
        return Err(MonteCarloError::NumericalFailure);
    }
    let total = count_as_f64(input.retained_count());
    let bound = 1.0 / total.log10();
    let value = total / time.max(bound);
    positive(value)?;
    Ok(EssEstimate {
        value,
        estimator,
        counts: SampleCounts::from_input(input),
        regularized: time < bound,
    })
}

/// Bounds/counts are checked before converting an order-statistic position.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "finite nonnegative indices below checked pooled storage count"
)]
const fn order_index(value: f64) -> usize {
    value as usize
}

/// Interpolate opposite-sign endpoints in `[-1, 1]` whose span is inexact in binary64.
fn interpolate_inexact_span(lower: f64, upper: f64, fraction: f64) -> f64 {
    let lower = lower / f64::MIN_POSITIVE;
    let upper = upper / f64::MIN_POSITIVE;
    // Smallest-normal units make every endpoint an integer multiple of EPSILON.
    // Boost tiny weights by another 2^52 to retain even subnormal product tails
    // when the anchor permits it. Larger anchors stay normal at such weights.
    let boost = if fraction < f64::EPSILON && lower.abs() <= f64::MAX * f64::EPSILON {
        f64::EPSILON.recip()
    } else {
        1.0
    };
    let weight = fraction * boost;
    // Expand lower + fraction * upper - fraction * lower without rounding the span.
    let upper_product = weight * upper;
    let lower_product = weight * lower;
    let mut parts = [
        lower * boost,
        upper_product,
        upper.mul_add(weight, -upper_product),
        -lower_product,
        lower.mul_add(-weight, lower_product),
    ];
    // Grow a nonoverlapping expansion of the exact interpolation, least part
    // first. Each addition retains both its rounded sum and its residual.
    for index in 1..parts.len() {
        let (smaller, current) = parts.split_at_mut(index);
        for part in smaller {
            (current[0], *part) = sum_with_roundoff(current[0], *part);
        }
    }
    let mut nonzero = parts.into_iter().rev().filter(|&part| part != 0.0);
    let mut leading = nonzero.next().unwrap_or(0.0);
    let mut tail = 0.0;
    for part in nonzero.by_ref() {
        (leading, tail) = sum_with_roundoff(leading, part);
        if tail != 0.0 {
            break;
        }
    }
    let rounded = leading / boost * f64::MIN_POSITIVE;
    let offset = (rounded / f64::MIN_POSITIVE).mul_add(-boost, leading);
    let direction = if offset == 0.0 { tail } else { offset };
    if direction == 0.0 {
        return rounded;
    }
    let adjacent = if direction > 0.0 {
        rounded.next_up()
    } else {
        rounded.next_down()
    };
    // Compare the unrounded tail with the distance remaining to the output
    // midpoint. Lower expansion terms decide its side only on equality.
    let half_gap = (adjacent - rounded).abs() / f64::MIN_POSITIVE * (0.5 * boost);
    let sign = direction.signum();
    let residual = (sign * tail, sign * nonzero.next().unwrap_or(0.0));
    let midpoint = (half_gap - offset.abs(), 0.0);
    if residual > midpoint || (residual == midpoint && rounded.to_bits() & 1 != 0) {
        adjacent
    } else {
        rounded
    }
}

/// Type 7 with anchored/convex interpolation to avoid finite-range overflow.
fn quantile(draws: &mut [f64], p: QuantileProbability) -> f64 {
    quantile_from_order(draws.len(), p, |index| {
        adjacent_order_statistics(draws, index)
    })
}

fn quantile_from_order(
    count: usize,
    p: QuantileProbability,
    adjacent: impl FnOnce(usize) -> (f64, f64),
) -> f64 {
    let position = count_as_f64(count - 1) * p.0;
    let index = order_index(position.floor());
    let fraction = position - position.floor();
    let (lower, upper) = adjacent(index);
    #[expect(clippy::float_cmp, reason = "only an exact half selects the midpoint")]
    if fraction == 0.5 {
        return lower.midpoint(upper);
    }
    if lower.is_sign_negative() == upper.is_sign_negative() {
        // Anchor at the nearer endpoint. A rounded span near a power of two
        // can otherwise include the upper observation in the indicator.
        if fraction > 0.5 {
            (lower - upper).mul_add(1.0 - fraction, upper)
        } else {
            (upper - lower).mul_add(fraction, lower)
        }
    } else if lower >= -1.0 && upper <= 1.0 {
        let (span, roundoff) = sum_with_roundoff(upper, -lower);
        if roundoff == 0.0 {
            // An exact span lets the FMA round directly in the original units.
            span.mul_add(fraction, lower)
        } else {
            interpolate_inexact_span(lower, upper, fraction)
        }
    } else {
        (1.0 - fraction).mul_add(lower, fraction * upper)
    }
}

/// Check external beta inversion rather than accepting a finite-looking sentinel.
fn beta_quantile(a: f64, b: f64, p: f64) -> Result<f64, MonteCarloError> {
    let (mut lower, mut upper) = (0.0_f64, 1.0_f64);
    for _ in 0..80 {
        let middle = lower.midpoint(upper);
        if middle <= lower || middle >= upper {
            break;
        }
        let cdf = beta_reg(a, b, middle);
        if !cdf.is_finite() || !(0.0..=1.0).contains(&cdf) {
            return Err(MonteCarloError::NumericalFailure);
        }
        if cdf < p {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let x = lower.midpoint(upper);
    if !x.is_finite() || x <= 0.0 || x >= 1.0 {
        return Err(MonteCarloError::NumericalFailure);
    }
    let residual = beta_reg(a, b, x) - p;
    if !residual.is_finite() || residual.abs() > 1e-8 {
        return Err(MonteCarloError::NumericalFailure);
    }
    Ok(x)
}

fn positive(value: f64) -> Result<(), MonteCarloError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(MonteCarloError::NumericalFailure)
    }
}

#[cfg(test)]
mod tests {
    use super::split_time;

    #[test]
    fn split_time_caps_rising_pairs_and_stops_on_the_raw_pair() {
        // Pair sums 1.5, 0.5, 1.0, 0.75 cap to 1.5, 0.5, 0.5, 0.5.
        // The next pair is negative, so only its positive even term counts.
        // Indexing past it would also fail the test.
        let lags = [
            1.0, 0.5, 0.125, 0.375, 0.75, 0.25, 0.125, 0.625, 0.125, -0.5,
        ];
        let time = split_time(20, |lag| lags[lag]);
        assert_eq!(time.to_bits(), 5.125_f64.to_bits());
    }
}

//! Trace recording and export helpers for MCMC diagnostics.
//!
//! This module stores numeric observable traces independently from plotting,
//! notebook rendering. Scalar columns can be analyzed with [`crate::Autocorrelation`]. A [`Trace`]
//! contains one row per completed step, a stable [`ChainId`], accept/reject
//! metadata through [`TraceStepOutcome`], the chain's cached target
//! log-probability, and caller-defined numeric observable columns.
//!
//! # Acceptance signal availability by stepping path
//!
//! Populating accept/reject metadata requires an acceptance signal from the
//! step that produced the row, and the three stepping paths expose different
//! information:
//!
//! - In-place stepping ([`Chain::step_mut`](crate::Chain::step_mut) and
//!   [`Sampler::step_mut`](crate::Sampler::step_mut)) returns a [`Step`] with
//!   proposal metadata and an exact [`StepOutcome`].
//! - Delayed stepping ([`Chain::step_delayed`](crate::Chain::step_delayed) and
//!   [`Sampler::step_delayed`](crate::Sampler::step_delayed)) returns the same
//!   [`Step`]/[`StepOutcome`] telemetry shape.
//! - Convert either structured step with the [`From`] implementations on
//!   [`TraceStepOutcome`].
//! - By-value stepping ([`Chain::step`](crate::Chain::step) and
//!   [`Sampler::step`](crate::Sampler::step)) returns a [`Step`] whose unit
//!   metadata preserves the same exact outcome signal.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::error::Error;
use std::fmt;
use std::io::{self, Write};

use crate::{Chain, Step, StepOutcome};

/// Stable identifier for one recorded Markov chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[must_use]
pub struct ChainId(usize);

impl ChainId {
    /// Create a chain identifier from a caller-owned index.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::ChainId;
    ///
    /// let id = ChainId::new(2);
    /// assert_eq!(id.get(), 2);
    /// ```
    pub const fn new(id: usize) -> Self {
        Self(id)
    }

    /// Return the raw chain identifier.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::ChainId;
    ///
    /// assert_eq!(ChainId::new(7).get(), 7);
    /// ```
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl fmt::Display for ChainId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Acceptance/proposal outcome recorded for one trace row.
///
/// Uses the same three cases as [`StepOutcome`]. Convert a completed [`Step`]
/// with [`From`] so acceptance and proposal presence describe that transition.
/// This value alone does not prove which chain or step produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct TraceStepOutcome {
    outcome: StepOutcome,
}

impl TraceStepOutcome {
    /// A concrete proposal was accepted.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::TraceStepOutcome;
    ///
    /// let outcome = TraceStepOutcome::accepted();
    /// assert!(outcome.is_accepted());
    /// assert!(outcome.has_proposal());
    /// ```
    pub const fn accepted() -> Self {
        Self {
            outcome: StepOutcome::Accepted,
        }
    }

    /// A concrete proposal was rejected by the Metropolis-Hastings draw.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::TraceStepOutcome;
    ///
    /// let outcome = TraceStepOutcome::rejected_proposal();
    /// assert!(!outcome.is_accepted());
    /// assert!(outcome.has_proposal());
    /// ```
    pub const fn rejected_proposal() -> Self {
        Self {
            outcome: StepOutcome::RejectedProposal,
        }
    }

    /// No concrete proposal was available, so the step was a self-loop.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::TraceStepOutcome;
    ///
    /// let outcome = TraceStepOutcome::no_proposal();
    /// assert!(!outcome.is_accepted());
    /// assert!(!outcome.has_proposal());
    /// ```
    pub const fn no_proposal() -> Self {
        Self {
            outcome: StepOutcome::NoProposal,
        }
    }

    /// Convert a concrete proposal's boolean acceptance result.
    ///
    /// Use [`From<&crate::Step<_>>`](Self) for crate-produced structured step
    /// telemetry. This adapter is for external sources that expose only a
    /// concrete proposal's boolean acceptance result. A `false` value is
    /// recorded as [`Self::rejected_proposal`], not [`Self::no_proposal`].
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::TraceStepOutcome;
    ///
    /// let accepted = TraceStepOutcome::from_proposal_acceptance(true);
    /// let rejected = TraceStepOutcome::from_proposal_acceptance(false);
    ///
    /// assert!(accepted.is_accepted());
    /// assert!(accepted.has_proposal());
    /// assert!(!rejected.is_accepted());
    /// assert!(rejected.has_proposal());
    /// ```
    pub const fn from_proposal_acceptance(accepted: bool) -> Self {
        if accepted {
            Self::accepted()
        } else {
            Self::rejected_proposal()
        }
    }

    /// Whether the step accepted and retained a concrete proposal.
    #[must_use]
    pub const fn is_accepted(self) -> bool {
        self.outcome.is_accepted()
    }

    /// Whether the step included a concrete proposal.
    #[must_use]
    pub const fn has_proposal(self) -> bool {
        self.outcome.has_proposal()
    }
}

impl From<StepOutcome> for TraceStepOutcome {
    fn from(outcome: StepOutcome) -> Self {
        Self { outcome }
    }
}

impl<I> From<&Step<I>> for TraceStepOutcome {
    fn from(step: &Step<I>) -> Self {
        step.outcome().into()
    }
}

/// One recorded post-step trace row.
///
/// A record intentionally owns its observable values so buffered traces,
/// merged traces, and exported rows remain self-contained. Long-running jobs
/// that do not need every row should instead send observations directly to a
/// streaming accumulator such as [`crate::OnlineStats`] or
/// [`crate::BinningAnalysis`] through the sampler's `*_observing_into` APIs.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct TraceRecord {
    chain_id: ChainId,
    step: usize,
    outcome: TraceStepOutcome,
    log_prob: f64,
    observable_values: Vec<f64>,
}

impl TraceRecord {
    /// Create one trace record from already-computed observable values.
    ///
    /// Most callers should use [`TraceRecorder::record`] so the step number and
    /// log-probability come from a live [`Chain`].  Use this constructor when
    /// assembling rows from an external source or merging trace data manually.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{ChainId, TraceRecord, TraceStepOutcome};
    ///
    /// let record = TraceRecord::new(
    ///     ChainId::new(0),
    ///     10,
    ///     TraceStepOutcome::accepted(),
    ///     -1.25,
    ///     vec![3.0, 0.5],
    /// );
    ///
    /// assert_eq!(record.step(), 10);
    /// assert_eq!(record.observable_values(), &[3.0, 0.5]);
    /// ```
    pub const fn new(
        chain_id: ChainId,
        step: usize,
        outcome: TraceStepOutcome,
        log_prob: f64,
        observable_values: Vec<f64>,
    ) -> Self {
        Self {
            chain_id,
            step,
            outcome,
            log_prob,
            observable_values,
        }
    }

    /// Chain identifier for this row.
    pub const fn chain_id(&self) -> ChainId {
        self.chain_id
    }

    /// Completed step number for this row.
    #[must_use]
    pub const fn step(&self) -> usize {
        self.step
    }

    /// Acceptance/proposal outcome for this row.
    pub const fn outcome(&self) -> TraceStepOutcome {
        self.outcome
    }

    /// Cached target log-probability after this step.
    #[must_use]
    pub const fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// Numeric observable values in the same order as the trace headers.
    #[must_use]
    pub fn observable_values(&self) -> &[f64] {
        &self.observable_values
    }
}

/// Errors returned while constructing trace data or selecting observable columns.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TraceError {
    /// An observable name was empty.
    #[non_exhaustive]
    EmptyObservableName {
        /// Zero-based position of the empty name.
        index: usize,
    },
    /// An observable name appeared more than once.
    #[non_exhaustive]
    DuplicateObservableName {
        /// Duplicated observable name.
        name: String,
    },
    /// An observable name collides with a fixed CSV metadata column.
    #[non_exhaustive]
    ReservedObservableName {
        /// Reserved metadata column name.
        name: String,
    },
    /// A requested observable name was not present in the trace header.
    #[non_exhaustive]
    UnknownObservable {
        /// Requested observable name, matched exactly and case-sensitively.
        name: String,
    },
    /// A row had a different number of values than the trace header.
    #[non_exhaustive]
    ObservableCountMismatch {
        /// Number of values required by the header.
        expected: usize,
        /// Number of values provided for the row.
        actual: usize,
    },
    /// Two traces used different observable columns.
    #[non_exhaustive]
    ObservableNamesMismatch {
        /// Observable columns required by the receiving trace.
        expected: Vec<String>,
        /// Observable columns provided by the appended trace.
        actual: Vec<String>,
    },
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyObservableName { index, .. } => {
                write!(f, "observable name at index {index} is empty")
            }
            Self::DuplicateObservableName { name, .. } => {
                write!(f, "observable name {name:?} appears more than once")
            }
            Self::ReservedObservableName { name, .. } => {
                write!(f, "observable name {name:?} is reserved for trace metadata")
            }
            Self::UnknownObservable { name, .. } => {
                write!(f, "trace has no observable named {name:?}")
            }
            Self::ObservableCountMismatch {
                expected, actual, ..
            } => write!(
                f,
                "trace row has {actual} observable values, expected {expected}"
            ),
            Self::ObservableNamesMismatch {
                expected, actual, ..
            } => write!(
                f,
                "trace observable columns differ: expected {expected:?}, got {actual:?}"
            ),
        }
    }
}

impl Error for TraceError {}

/// Multi-chain numeric trace with shared observable columns.
///
/// Column names are nonempty, unique, and fixed at construction. The metadata
/// names `chain_id`, `step`, `accepted`, `proposed`, and `log_prob` are reserved.
/// Every stored row has exactly one value per column, in header order. Appending rows or
/// merging traces validates this alignment before changing the stored records.
/// Numeric values and step ordering are preserved without validation.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct Trace {
    observable_names: Vec<String>,
    records: Vec<TraceRecord>,
}

impl Trace {
    /// Create an empty trace with the given observable columns.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{Trace, TraceError};
    ///
    /// let trace = Trace::new(["energy", "magnetization"])?;
    ///
    /// assert!(trace.is_empty());
    /// assert_eq!(trace.observable_names(), &["energy", "magnetization"]);
    /// # Ok::<(), TraceError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if an observable name is empty, duplicated, or a
    /// reserved metadata column (`chain_id`, `step`, `accepted`, `proposed`, `log_prob`).
    pub fn new(
        observable_names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self, TraceError> {
        Ok(Self {
            observable_names: validate_observable_names(observable_names)?,
            records: Vec::new(),
        })
    }

    /// Observable column names.
    #[must_use]
    pub fn observable_names(&self) -> &[String] {
        &self.observable_names
    }

    /// Recorded rows.
    #[must_use]
    pub fn records(&self) -> &[TraceRecord] {
        &self.records
    }

    /// Whether the trace contains no rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Number of recorded rows.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.records.len()
    }

    /// Append one record.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{
    ///     ChainId, Trace, TraceError, TraceRecord, TraceStepOutcome,
    /// };
    ///
    /// let mut trace = Trace::new(["energy"])?;
    /// trace.push(TraceRecord::new(
    ///     ChainId::new(0),
    ///     1,
    ///     TraceStepOutcome::accepted(),
    ///     -2.0,
    ///     vec![2.0],
    /// ))?;
    ///
    /// assert_eq!(trace.len(), 1);
    /// # Ok::<(), TraceError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::ObservableCountMismatch`] if the row does not
    /// match this trace's observable columns. On error, this trace is unchanged.
    #[inline]
    pub fn push(&mut self, record: TraceRecord) -> Result<(), TraceError> {
        let actual = record.observable_values.len();
        let expected = self.observable_names.len();
        if actual != expected {
            return Err(TraceError::ObservableCountMismatch { expected, actual });
        }
        self.records.push(record);
        Ok(())
    }

    /// Append all rows from another trace with identical observable columns.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{Trace, TraceError};
    ///
    /// let mut combined = Trace::new(["energy"])?;
    /// let other = Trace::new(["energy"])?;
    ///
    /// combined.extend(other)?;
    /// assert!(combined.is_empty());
    /// # Ok::<(), TraceError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::ObservableNamesMismatch`] if the traces use
    /// different observable columns, including a different column order.
    /// On error, this trace is unchanged; the supplied `other` is consumed.
    pub fn extend(&mut self, other: Self) -> Result<(), TraceError> {
        if self.observable_names != other.observable_names {
            return Err(TraceError::ObservableNamesMismatch {
                expected: self.observable_names.clone(),
                actual: other.observable_names,
            });
        }
        self.records.extend(other.records);
        Ok(())
    }

    /// Iterate over rows for one chain.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{
    ///     ChainId, Trace, TraceError, TraceRecord, TraceStepOutcome,
    /// };
    ///
    /// let mut trace = Trace::new(["energy"])?;
    /// trace.push(TraceRecord::new(
    ///     ChainId::new(1),
    ///     1,
    ///     TraceStepOutcome::accepted(),
    ///     0.0,
    ///     vec![1.0],
    /// ))?;
    ///
    /// assert_eq!(trace.records_for_chain(ChainId::new(1)).count(), 1);
    /// assert_eq!(trace.records_for_chain(ChainId::new(0)).count(), 0);
    /// # Ok::<(), TraceError>(())
    /// ```
    pub fn records_for_chain(&self, chain_id: ChainId) -> impl Iterator<Item = &TraceRecord> + '_ {
        self.records
            .iter()
            .filter(move |record| record.chain_id == chain_id)
    }

    /// Borrow one named observable's values for one chain, in insertion order.
    ///
    /// Select by the exact, case-sensitive header name instead of maintaining a
    /// positional column index. Every matching row is retained, including
    /// rejected and no-proposal steps. A known column with no rows for
    /// `chain_id` produces an empty iterator.
    ///
    /// Column lookup costs `O(C)` for `C` columns; iteration scans the `R` trace
    /// rows in `O(R)` time. Success allocates nothing. The iterator borrows only
    /// this trace, so the supplied name need not outlive it. Use `.copied()`
    /// when collecting a scalar slice for [`crate::Autocorrelation::estimate`].
    ///
    /// Selection does not sort rows, discard burn-in, or validate step spacing
    /// or numeric values. Those responsibilities remain with the caller and
    /// the chosen estimator; use [`Self::records_for_chain`] to inspect steps.
    ///
    /// # Examples
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{
    ///     ChainId, Trace, TraceError, TraceRecord, TraceStepOutcome,
    /// };
    ///
    /// let chain_id = ChainId::new(0);
    /// let mut trace = Trace::new(["magnetization", "energy"])?;
    /// trace.push(TraceRecord::new(
    ///     chain_id, 1, TraceStepOutcome::accepted(), 0.0, vec![0.5, -2.0],
    /// ))?;
    /// let energy: Vec<_> = trace.observable_values(chain_id, "energy")?.copied().collect();
    /// assert_eq!(energy, [-2.0]);
    /// # Ok::<(), TraceError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::UnknownObservable`] when `observable` is not in
    /// [`Self::observable_names`], even if the trace or selected chain is empty.
    pub fn observable_values<'a>(
        &'a self,
        chain_id: ChainId,
        observable: &str,
    ) -> Result<impl Iterator<Item = &'a f64> + use<'a>, TraceError> {
        let column = self
            .observable_names
            .iter()
            .position(|name| name == observable)
            .ok_or_else(|| TraceError::UnknownObservable {
                name: observable.to_owned(),
            })?;
        // Trace::push and Trace::extend preserve header/row alignment. The
        // iterator's shared borrow prevents mutation from invalidating it.
        Ok(self
            .records_for_chain(chain_id)
            .map(move |row| &row.observable_values[column]))
    }

    /// Acceptance rate for one chain, counting no-proposal self-loops as
    /// rejected steps.
    ///
    /// Returns `0.0` when no rows exist for `chain_id`.
    ///
    /// ```
    /// use approx::assert_relative_eq;
    /// use markov_chain_monte_carlo::prelude::{
    ///     ChainId, Trace, TraceError, TraceRecord, TraceStepOutcome,
    /// };
    ///
    /// let mut trace = Trace::new(["energy"])?;
    /// trace.push(TraceRecord::new(
    ///     ChainId::new(0),
    ///     1,
    ///     TraceStepOutcome::accepted(),
    ///     0.0,
    ///     vec![1.0],
    /// ))?;
    /// trace.push(TraceRecord::new(
    ///     ChainId::new(0),
    ///     2,
    ///     TraceStepOutcome::rejected_proposal(),
    ///     0.0,
    ///     vec![1.0],
    /// ))?;
    ///
    /// assert_relative_eq!(trace.acceptance_rate(ChainId::new(0)), 0.5);
    /// # Ok::<(), TraceError>(())
    /// ```
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "trace lengths are diagnostic counters and fit in f64 for practical runs"
    )]
    pub fn acceptance_rate(&self, chain_id: ChainId) -> f64 {
        let mut accepted = 0_usize;
        let mut total = 0_usize;
        for record in self.records_for_chain(chain_id) {
            total = total.saturating_add(1);
            if record.outcome.is_accepted() {
                accepted = accepted.saturating_add(1);
            }
        }
        if total == 0 {
            0.0
        } else {
            accepted as f64 / total as f64
        }
    }

    /// Write the trace in CSV format.
    ///
    /// The fixed columns are `chain_id`, `step`, `accepted`, `proposed`, and
    /// `log_prob`, followed by the observable columns supplied when the trace
    /// was created.
    ///
    /// This does not flush the writer. When using a buffered writer, pass a
    /// mutable reference and flush it afterward to handle buffered I/O errors.
    ///
    /// ```
    /// # use std::io;
    /// use markov_chain_monte_carlo::prelude::{
    ///     ChainId, Trace, TraceError, TraceRecord, TraceStepOutcome,
    /// };
    /// # #[derive(Debug)]
    /// # enum ExampleError {
    /// #     Trace(TraceError),
    /// #     Io(io::Error),
    /// # }
    /// # impl From<TraceError> for ExampleError {
    /// #     fn from(err: TraceError) -> Self { Self::Trace(err) }
    /// # }
    /// # impl From<io::Error> for ExampleError {
    /// #     fn from(err: io::Error) -> Self { Self::Io(err) }
    /// # }
    ///
    /// let mut trace = Trace::new(["energy"])?;
    /// trace.push(TraceRecord::new(
    ///     ChainId::new(0),
    ///     1,
    ///     TraceStepOutcome::accepted(),
    ///     -1.0,
    ///     vec![1.5],
    /// ))?;
    ///
    /// let mut csv = Vec::new();
    /// trace.write_csv(&mut csv)?;
    ///
    /// assert_eq!(
    ///     csv,
    ///     b"chain_id,step,accepted,proposed,log_prob,energy\n0,1,true,true,-1,1.5\n",
    /// );
    /// # Ok::<(), ExampleError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns any I/O error reported by `writer` during serialization. The
    /// writer may contain a partial CSV on error; the trace remains unchanged.
    pub fn write_csv(&self, mut writer: impl Write) -> io::Result<()> {
        writer.write_all(b"chain_id,step,accepted,proposed,log_prob")?;
        for name in &self.observable_names {
            writer.write_all(b",")?;
            write_csv_field(&mut writer, name)?;
        }
        writer.write_all(b"\n")?;

        for record in &self.records {
            write!(
                writer,
                "{},{},{},{},{}",
                record.chain_id.get(),
                record.step,
                record.outcome.is_accepted(),
                record.outcome.has_proposal(),
                record.log_prob
            )?;
            for value in &record.observable_values {
                write!(writer, ",{value}")?;
            }
            writer.write_all(b"\n")?;
        }
        Ok(())
    }
}

/// Recorder for one chain within a multi-chain trace.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct TraceRecorder {
    chain_id: ChainId,
    trace: Trace,
}

impl TraceRecorder {
    /// Create a recorder for one chain.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::{ChainId, TraceError, TraceRecorder};
    ///
    /// let recorder = TraceRecorder::new(ChainId::new(3), ["energy"])?;
    ///
    /// assert_eq!(recorder.chain_id(), ChainId::new(3));
    /// assert_eq!(recorder.trace().observable_names(), &["energy"]);
    /// # Ok::<(), TraceError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TraceError`] if an observable name is empty, duplicated, or a
    /// reserved metadata column (`chain_id`, `step`, `accepted`, `proposed`, `log_prob`).
    pub fn new(
        chain_id: ChainId,
        observable_names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self, TraceError> {
        Ok(Self {
            chain_id,
            trace: Trace::new(observable_names)?,
        })
    }

    /// Chain identifier used by this recorder.
    pub const fn chain_id(&self) -> ChainId {
        self.chain_id
    }

    /// Borrow the accumulated trace.
    #[must_use]
    pub const fn trace(&self) -> &Trace {
        &self.trace
    }

    /// Consume the recorder and return the accumulated trace.
    pub fn into_trace(self) -> Trace {
        self.trace
    }

    /// Record the current state of `chain` after a completed step.
    ///
    /// Observable values must be supplied in the same order as the recorder's
    /// observable names. Only one row is buffered, and width is checked before append.
    /// If collection unwinds or the row width is rejected, the recorder is
    /// unchanged. Recording neither advances nor rolls back the supplied chain.
    ///
    /// ```
    /// use markov_chain_monte_carlo::prelude::by_value::Proposal;
    /// use markov_chain_monte_carlo::prelude::{
    ///     Chain, ChainId, McmcError, Target, TraceError, TraceRecorder,
    /// };
    ///
    /// # #[derive(Debug)]
    /// # enum ExampleError {
    /// #     Mcmc(McmcError),
    /// #     Trace(TraceError),
    /// # }
    /// # impl From<McmcError> for ExampleError {
    /// #     fn from(err: McmcError) -> Self { Self::Mcmc(err) }
    /// # }
    /// # impl From<TraceError> for ExampleError {
    /// #     fn from(err: TraceError) -> Self { Self::Trace(err) }
    /// # }
    ///
    /// struct Flat;
    /// impl Target<i32> for Flat {
    ///     fn log_prob(&self, _: &i32) -> f64 { 0.0 }
    /// }
    ///
    /// struct FlipBits;
    /// impl Proposal<i32> for FlipBits {
    ///     fn propose<R: rand::Rng + ?Sized>(&self, value: &i32, _: &mut R) -> i32 { value ^ 0b111 }
    /// }
    /// let mut chain = Chain::new(3, &Flat)?;
    /// let step = chain.step(&Flat, &FlipBits, &mut rand::rng())?;
    /// let mut recorder = TraceRecorder::new(ChainId::new(0), ["value"])?;
    ///
    /// recorder.record(&chain, (&step).into(), [f64::from(*chain.state())])?;
    /// assert_eq!(recorder.trace().records()[0].step(), 1);
    ///
    /// assert_eq!(recorder.trace().records()[0].observable_values(), &[4.0]);
    /// # Ok::<(), ExampleError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::ObservableCountMismatch`] if `observable_values`
    /// does not match the recorder header.
    pub fn record<S>(
        &mut self,
        chain: &Chain<S>,
        outcome: TraceStepOutcome,
        observable_values: impl IntoIterator<Item = f64>,
    ) -> Result<(), TraceError> {
        let expected = self.trace.observable_names.len();
        // A short row ends at its first None, even if the producer can resume.
        let mut row = observable_values.into_iter().fuse();
        let (minimum, maximum) = row.size_hint();
        // Do not short-circuit ordinary producers. Their final read can fail
        // even when their size hint is exact.
        if maximum == Some(minimum) && std::alloc::Layout::array::<f64>(minimum).is_err() {
            return Err(TraceError::ObservableCountMismatch {
                expected,
                actual: minimum,
            });
        }
        // Keep at most one row, even for a producer with an unknown width.
        let values: Vec<_> = row.by_ref().take(expected).collect();
        let actual = row.fold(values.len(), |count, _| count.saturating_add(1));
        if actual != expected {
            return Err(TraceError::ObservableCountMismatch { expected, actual });
        }
        let record = TraceRecord::new(
            self.chain_id,
            chain.total_steps(),
            outcome,
            chain.log_prob(),
            values,
        );
        self.trace.push(record)
    }
}

/// Validate trace observable names before storing them as CSV/header metadata.
///
/// This centralizes the non-empty and uniqueness checks so every trace row can
/// rely on stable, unambiguous observable columns.
fn validate_observable_names(
    observable_names: impl IntoIterator<Item = impl Into<String>>,
) -> Result<Vec<String>, TraceError> {
    // Validate as we read. An invalid first name must not cause an allocation
    // for the producer's entire advertised length.
    let mut positions = BTreeMap::new();
    for (index, name) in observable_names.into_iter().enumerate() {
        let name = name.into();
        if name.is_empty() {
            return Err(TraceError::EmptyObservableName { index });
        }
        if matches!(
            name.as_str(),
            "chain_id" | "step" | "accepted" | "proposed" | "log_prob"
        ) {
            return Err(TraceError::ReservedObservableName { name });
        }
        match positions.entry(name) {
            Entry::Vacant(entry) => {
                entry.insert(index);
            }
            Entry::Occupied(entry) => {
                return Err(TraceError::DuplicateObservableName {
                    name: entry.remove_entry().0,
                });
            }
        }
    }
    let mut names = vec![String::new(); positions.len()];
    for (name, index) in positions {
        names[index] = name;
    }
    Ok(names)
}

/// Write one CSV field, quoting it only when CSV syntax requires escaping.
fn write_csv_field(writer: &mut impl Write, value: &str) -> io::Result<()> {
    if value.contains([',', '"', '\n', '\r']) {
        writer.write_all(b"\"")?;
        for byte in value.bytes() {
            if byte == b'"' {
                writer.write_all(b"\"\"")?;
            } else {
                writer.write_all(&[byte])?;
            }
        }
        writer.write_all(b"\"")?;
    } else {
        writer.write_all(value.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use approx::assert_relative_eq;

    use super::*;
    use crate::Target;

    struct Flat;

    impl Target<i32> for Flat {
        fn log_prob(&self, _: &i32) -> f64 {
            0.0
        }
    }

    #[test]
    fn recorder_collects_chain_rows() -> Result<(), TraceError> {
        let chain = Chain::new(3, &Flat).expect("flat target has valid log-probability");
        let mut recorder = TraceRecorder::new(ChainId::new(2), ["energy", "magnetization"])?;

        recorder.record(&chain, TraceStepOutcome::accepted(), [1.25_f64, -0.5_f64])?;

        let trace = recorder.trace();
        assert_eq!(trace.len(), 1);
        assert_eq!(trace.records()[0].chain_id(), ChainId::new(2));
        assert_eq!(trace.records()[0].step(), 0);
        assert_eq!(trace.records()[0].outcome(), TraceStepOutcome::accepted());
        assert_relative_eq!(trace.records()[0].log_prob(), 0.0);
        assert_eq!(trace.records()[0].observable_values(), &[1.25, -0.5]);
        assert_relative_eq!(trace.acceptance_rate(ChainId::new(2)), 1.0);
        Ok(())
    }

    #[test]
    fn recorder_accessors_return_metadata_and_trace() -> Result<(), TraceError> {
        let recorder = TraceRecorder::new(ChainId::new(7), ["energy"])?;

        assert_eq!(recorder.chain_id(), ChainId::new(7));
        assert_eq!(recorder.trace().observable_names(), &["energy"]);

        let trace = recorder.into_trace();
        assert_eq!(trace.observable_names(), &["energy"]);
        assert!(trace.is_empty());
        Ok(())
    }

    #[test]
    fn recorder_stops_at_the_first_end_of_a_short_row() {
        let chain = Chain::new(3, &Flat).unwrap();
        let mut recorder =
            TraceRecorder::new(ChainId::new(7), ["magnetization", "energy"]).unwrap();
        let before = recorder.clone();
        let mut rows = [Some(1.0), None, Some(2.0), Some(3.0)].into_iter();
        let row = iter::from_fn(|| rows.next().flatten());
        assert_eq!(
            recorder.record(&chain, TraceStepOutcome::accepted(), row),
            Err(TraceError::ObservableCountMismatch {
                expected: 2,
                actual: 1,
            })
        );
        assert_eq!(recorder, before);
        assert_eq!(rows.next(), Some(Some(2.0)));
    }

    #[test]
    fn recorder_retries_after_rejected_or_interrupted_collection() {
        let chain = Chain::new(3, &Flat).unwrap();
        let mut recorder =
            TraceRecorder::new(ChainId::new(7), ["energy", "magnetization"]).unwrap();
        recorder
            .record(&chain, TraceStepOutcome::accepted(), [1.25, -0.5])
            .unwrap();

        let before = recorder.clone();
        for (result, actual) in [
            (
                recorder.record(
                    &chain,
                    TraceStepOutcome::accepted(),
                    iter::repeat_n(0.0, usize::MAX),
                ),
                usize::MAX,
            ),
            (
                recorder.record(
                    &chain,
                    TraceStepOutcome::accepted(),
                    [1.0; 5].into_iter().filter(|_| true),
                ),
                5,
            ),
        ] {
            assert_eq!(
                result,
                Err(TraceError::ObservableCountMismatch {
                    expected: 2,
                    actual
                })
            );
        }
        assert_eq!(recorder, before);

        for collected_before_panic in 0..=2 {
            let before = recorder.clone();
            assert_eq!(
                recorder.record(&chain, TraceStepOutcome::no_proposal(), [9.0]),
                Err(TraceError::ObservableCountMismatch {
                    expected: 2,
                    actual: 1,
                })
            );
            assert_eq!(recorder, before);

            // Fail before any value, after a partial row, and after exactly
            // the expected width. None may publish an incomplete row.
            let interrupted = catch_unwind(AssertUnwindSafe(|| {
                let values = (0..collected_before_panic)
                    .map(f64::from)
                    .chain(iter::once_with(|| panic!("injected collection failure")));
                recorder.record(&chain, TraceStepOutcome::accepted(), values)
            }));
            assert!(interrupted.is_err());
            assert_eq!(recorder, before);

            recorder
                .record(&chain, TraceStepOutcome::no_proposal(), [3.0, 4.0])
                .unwrap();
            assert_eq!(recorder.trace().len(), before.trace().len() + 1);
            assert_eq!(
                recorder.trace().records()[..before.trace().len()],
                *before.trace().records()
            );
            assert_eq!(
                recorder.trace().records().last().unwrap(),
                &TraceRecord::new(
                    ChainId::new(7),
                    0,
                    TraceStepOutcome::no_proposal(),
                    0.0,
                    vec![3.0, 4.0],
                )
            );
        }
    }

    #[test]
    fn chain_id_display_formats_raw_identifier() {
        assert_eq!(ChainId::new(42).to_string(), "42");
    }

    #[test]
    fn trace_rejects_invalid_names_before_allocating_the_advertised_header() {
        assert_eq!(
            Trace::new(iter::repeat_n("", usize::MAX)).unwrap_err(),
            TraceError::EmptyObservableName { index: 0 }
        );
        assert_eq!(
            TraceRecorder::new(ChainId::new(0), iter::repeat_n("step", usize::MAX)).unwrap_err(),
            TraceError::ReservedObservableName {
                name: "step".to_owned()
            }
        );
        assert_eq!(
            Trace::new(iter::repeat_n("energy", usize::MAX)).unwrap_err(),
            TraceError::DuplicateObservableName {
                name: "energy".to_owned()
            }
        );
    }

    #[test]
    fn trace_rejects_bad_headers_and_row_widths() {
        assert_eq!(
            Trace::new(["energy", ""]).unwrap_err(),
            TraceError::EmptyObservableName { index: 1 }
        );
        assert_eq!(
            Trace::new(["energy", "energy"]).unwrap_err(),
            TraceError::DuplicateObservableName {
                name: "energy".to_owned()
            }
        );

        let mut trace = Trace::new(["energy"]).unwrap();
        trace
            .push(TraceRecord::new(
                ChainId::new(0),
                1,
                TraceStepOutcome::accepted(),
                -1.0,
                vec![2.0],
            ))
            .unwrap();
        let before = trace.clone();
        let record = TraceRecord::new(
            ChainId::new(0),
            2,
            TraceStepOutcome::accepted(),
            0.0,
            vec![1.0, 2.0],
        );
        assert_eq!(
            trace.push(record).unwrap_err(),
            TraceError::ObservableCountMismatch {
                expected: 1,
                actual: 2
            }
        );
        assert_eq!(trace, before);
    }

    #[test]
    fn trace_error_display_messages_include_context() {
        let missing = TraceError::UnknownObservable {
            name: "energy".to_owned(),
        };
        assert!(missing.to_string().contains("energy"));
        assert_eq!(
            TraceError::EmptyObservableName { index: 3 }.to_string(),
            "observable name at index 3 is empty"
        );
        assert_eq!(
            TraceError::DuplicateObservableName {
                name: "energy".to_owned()
            }
            .to_string(),
            "observable name \"energy\" appears more than once"
        );
        assert_eq!(
            TraceError::ObservableCountMismatch {
                expected: 2,
                actual: 1
            }
            .to_string(),
            "trace row has 1 observable values, expected 2"
        );
        assert_eq!(
            TraceError::ObservableNamesMismatch {
                expected: vec!["energy".to_owned()],
                actual: vec!["magnetization".to_owned()]
            }
            .to_string(),
            "trace observable columns differ: expected [\"energy\"], got [\"magnetization\"]"
        );
    }

    #[test]
    fn trace_extend_rejects_mismatched_headers() {
        let mut trace = Trace::new(["energy"]).expect("valid observable name");
        trace
            .push(TraceRecord::new(
                ChainId::new(0),
                1,
                TraceStepOutcome::accepted(),
                -1.0,
                vec![2.0],
            ))
            .unwrap();
        let before = trace.clone();
        let mut other = Trace::new(["energy", "magnetization"]).expect("valid observable names");
        other
            .push(TraceRecord::new(
                ChainId::new(1),
                1,
                TraceStepOutcome::no_proposal(),
                -3.0,
                vec![4.0, 5.0],
            ))
            .unwrap();

        assert_eq!(
            trace.extend(other).unwrap_err(),
            TraceError::ObservableNamesMismatch {
                expected: vec!["energy".to_owned()],
                actual: vec!["energy".to_owned(), "magnetization".to_owned()]
            }
        );
        assert_eq!(trace, before);
    }

    #[test]
    fn trace_extend_appends_matching_records() -> Result<(), TraceError> {
        let mut trace = Trace::new(["energy"])?;
        let mut other = Trace::new(["energy"])?;
        other
            .push(TraceRecord::new(
                ChainId::new(1),
                9,
                TraceStepOutcome::accepted(),
                -3.5,
                vec![-7.0],
            ))
            .expect("row width matches");

        trace.extend(other)?;

        assert_eq!(trace.len(), 1);
        assert_eq!(trace.records()[0].chain_id(), ChainId::new(1));
        assert_eq!(trace.records()[0].step(), 9);
        assert_eq!(trace.records()[0].observable_values(), &[-7.0]);
        Ok(())
    }

    #[test]
    fn trace_extend_reports_equal_width_name_mismatch() {
        let mut trace = Trace::new(["energy"]).expect("valid observable name");
        let other = Trace::new(["magnetization"]).expect("valid observable name");

        assert_eq!(
            trace.extend(other).unwrap_err(),
            TraceError::ObservableNamesMismatch {
                expected: vec!["energy".to_owned()],
                actual: vec!["magnetization".to_owned()]
            }
        );
    }

    #[test]
    fn trace_writes_csv() -> Result<(), io::Error> {
        let mut trace = Trace::new(["energy", "quoted,name"]).expect("valid observable names");
        trace
            .push(TraceRecord::new(
                ChainId::new(0),
                1,
                TraceStepOutcome::rejected_proposal(),
                -2.5,
                vec![3.0, 4.0],
            ))
            .expect("row width matches");

        let mut csv = Vec::new();
        trace.write_csv(&mut csv)?;

        let csv = String::from_utf8(csv).expect("CSV is valid UTF-8");
        assert_eq!(
            csv,
            "chain_id,step,accepted,proposed,log_prob,energy,\"quoted,name\"\n\
             0,1,false,true,-2.5,3,4\n"
        );
        Ok(())
    }

    #[test]
    fn trace_csv_escapes_quoted_headers() -> Result<(), io::Error> {
        let mut trace = Trace::new([r#"quote"field"#]).expect("valid observable name");
        trace
            .push(TraceRecord::new(
                ChainId::new(0),
                1,
                TraceStepOutcome::accepted(),
                0.0,
                vec![1.0],
            ))
            .expect("row width matches");

        let mut csv = Vec::new();
        trace.write_csv(&mut csv)?;

        let csv = String::from_utf8(csv).expect("CSV is valid UTF-8");
        assert_eq!(
            csv,
            "chain_id,step,accepted,proposed,log_prob,\"quote\"\"field\"\n\
             0,1,true,true,0,1\n"
        );
        Ok(())
    }

    #[test]
    fn trace_write_csv_propagates_row_write_errors() {
        struct FailAfter {
            accepted: usize,
            limit: usize,
        }

        impl Write for FailAfter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.accepted >= self.limit {
                    return Err(io::Error::other("writer full"));
                }
                let remaining = self.limit - self.accepted;
                let written = remaining.min(buf.len());
                self.accepted += written;
                Ok(written)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut trace = Trace::new(["energy"]).expect("valid observable name");
        trace
            .push(TraceRecord::new(
                ChainId::new(0),
                1,
                TraceStepOutcome::accepted(),
                0.0,
                vec![1.0],
            ))
            .expect("row width matches");
        let mut writer = FailAfter {
            accepted: 0,
            limit: "chain_id,step,accepted,proposed,log_prob,energy\n".len(),
        };

        let err = trace.write_csv(&mut writer).unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(err.to_string(), "writer full");
        writer.flush().expect("flush is infallible for test writer");
    }

    #[test]
    fn delayed_step_outcome_converts_to_trace_outcome() {
        assert_eq!(
            TraceStepOutcome::from(StepOutcome::Accepted),
            TraceStepOutcome::accepted()
        );
        assert_eq!(
            TraceStepOutcome::from(StepOutcome::RejectedProposal),
            TraceStepOutcome::rejected_proposal()
        );
        assert_eq!(
            TraceStepOutcome::from(StepOutcome::NoProposal),
            TraceStepOutcome::no_proposal()
        );
    }

    #[test]
    fn delayed_step_reference_converts_to_trace_outcome() {
        let step = Step::no_proposal(None::<()>, 0.0);

        assert_eq!(
            TraceStepOutcome::from(&step),
            TraceStepOutcome::no_proposal()
        );
    }

    #[test]
    fn proposal_acceptance_adapter_preserves_proposal_presence() {
        assert_eq!(
            TraceStepOutcome::from_proposal_acceptance(true),
            TraceStepOutcome::accepted()
        );
        assert_eq!(
            TraceStepOutcome::from_proposal_acceptance(false),
            TraceStepOutcome::rejected_proposal()
        );
    }

    #[test]
    fn empty_chain_acceptance_rate_is_zero() -> Result<(), TraceError> {
        let trace = Trace::new(["energy"])?;

        assert_relative_eq!(trace.acceptance_rate(ChainId::new(0)), 0.0);
        Ok(())
    }

    #[test]
    fn trace_names_cannot_shadow_csv_metadata() {
        for name in ["chain_id", "step", "accepted", "proposed", "log_prob"] {
            let expected = TraceError::ReservedObservableName {
                name: name.to_owned(),
            };
            assert_eq!(Trace::new([name]).unwrap_err(), expected);
            assert_eq!(
                TraceRecorder::new(ChainId::new(0), [name]).unwrap_err(),
                expected
            );
        }
        let trace = Trace::new(["energy", "Step"]).unwrap();
        let mut csv = Vec::new();
        trace.write_csv(&mut csv).unwrap();
        assert_eq!(
            csv,
            b"chain_id,step,accepted,proposed,log_prob,energy,Step\n"
        );
    }
}

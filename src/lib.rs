#![cfg_attr(any(doc, doctest), doc = include_str!("../README.md"))]

//! ---
//! # API contract
//!
//! [`Target::log_prob`] should return an unnormalized natural log-probability
//! or log-density.  Additive constants are fine because Metropolis-Hastings
//! only uses differences, but arbitrary scores or logits will sample a
//! different distribution.
//!
//! Each transition uses the standard Metropolis-Hastings acceptance rule:
//!
//! ```text
//! alpha(x, y) = min(1, exp(log pi(y) - log pi(x) + log q(x | y) - log q(y | x)))
//! ```
//!
//! Proposal implementations must describe the same concrete transition in both
//! the generated move and `log_q_ratio`.  Irreducibility, convergence, and the
//! scientific meaning of observables remain caller responsibilities.
//!
//! # Tracing contract
//!
//! The optional `tracing` feature emits TRACE events for completed by-value,
//! in-place, delayed, and checked delayed steps, including direct [`Chain`]
//! calls and iterator steps. Each event reports `kernel` (`by_value`,
//! `in_place`, `delayed`, or `delayed_checked`), `step`, `accepted`, `proposed`,
//! `acceptance_rate`, and `log_prob` under the `markov_chain_monte_carlo` target.
//! Metrics describe the retained state after commit or rollback. No-proposal
//! self-loops count as rejections; failed steps emit no completion event.
//! Observation or accumulation errors occur after a completed transition, so
//! that transition still has an event. The instrumentation does not evaluate
//! targets, draw random numbers, or construct proposal-specific metadata.
//!
//! `step` and `acceptance_rate` match [`Chain::total_steps`] and
//! [`Chain::acceptance_rate`], including counter resets, restored checkpoints,
//! and saturation. They are cumulative chain metrics, not per-run metrics.
//! Each DEBUG loop span records requested `steps` and the initial `start_step`.
//! Unthinned spans use the corresponding run method's name; thinned methods
//! share `run_thinning_loop` with a `thin_interval` field. Warmup methods share
//! `warm_up`. Chunk wrappers use the underlying run span, except
//! [`Sampler::run_delayed_chunk_observing`], which has its own loop span.
//! Sampling exits its loop spans on early returns and unwinding. Callers can add parent
//! spans to identify chains or application phases.
//!
//! Subscriber callbacks run synchronously; their cost is part of sampling
//! time. With the feature disabled, all instrumentation is compiled out.
//! The library never installs a subscriber or changes global filters.
//!
//! # Tracing subscriber setup
//!
//! Enable the `tracing` feature in your dependency and add
//! [`tracing`](https://docs.rs/tracing/) and [`tracing-subscriber`](https://docs.rs/tracing-subscriber/) to your application. This example installs a subscriber
//! for the current thread.
//!
//! ```rust
//! # #[cfg(feature = "tracing")]
//! # {
//! let subscriber = tracing_subscriber::fmt()
//!     .with_max_level(tracing::Level::TRACE)
//!     .finish();
//! let _guard = tracing::subscriber::set_default(subscriber);
//! tracing::debug_span!("sample_chain", chain_id = 0).in_scope(|| {
//!     // Run your Chain or Sampler here.
//! });
//! # }
//! ```
//!
//! The library emits under the `markov_chain_monte_carlo` target and leaves subscriber configuration to the application. DEBUG spans surround bulk sampling,
//! observation, thinning, and adaptive warmup loops. TRACE events report every completed step, including transitions skipped by observation thinning. They
//! contain `kernel`, `step`, `accepted`, `proposed`, `acceptance_rate`, and the resulting state's `log_prob`. For applications using an environment filter,
//! `RUST_LOG=markov_chain_monte_carlo=trace` enables these events.
//!
//! Install a thread-local subscriber on each sampling worker before creating its chain span. An application can also install a
//! [process-wide default subscriber](https://docs.rs/tracing/latest/tracing/subscriber/fn.set_global_default.html) for its workers.
//! If the subscriber filters by target, enable the application span's target at its level.
//!
//! TRACE output can be expensive for long runs; select DEBUG for loop spans alone. Disabling the Cargo feature removes all instrumentation and its runtime
//! dependency. Step counts and acceptance rates follow the chain counters, including resets and checkpoint restoration. Failed transitions emit no completion
//! event; an observation error after a completed transition does not remove that transition's event.
//!
//! # API migration
//!
//! When migrating from the previous in-place API, add `ProposalMut::Info`, implement `info` (and optionally `no_proposal_info`), make proposal mutation hooks
//! accept `&mut self`, and read the `Step` returned by `Chain::step_mut` or `Sampler::step_mut` instead of a boolean. Rejection must restore both the state and
//! proposal-internal transition state. Keep telemetry hooks observational because bulk execution may skip them. For earlier thinning and
//! delayed-telemetry APIs, replace raw thinning `usize` arguments with a parsed `ThinningInterval`, handle the underlying sampler or observation error directly
//! instead of matching `ThinningError::Run`, and replace `Step` field reads with the corresponding `outcome()`, `info()`, `log_prob_before()`,
//! `log_prob_after()`, and `log_alpha()` accessors.
//!
//! By-value `Chain::step` and `Sampler::step` now return `Step<()>`, and the by-value `Sampler` iterator yields `Result<Step<()>, McmcError>`; inspect or
//! explicitly discard that telemetry where older code expected `()`. Construct `DiscreteProposalRatio` with the source-to-destination and
//! destination-to-source endpoint weights as well as their normalizers. With the `serde` feature, `Sampler` now uses the same canonical checkpoint shape as its
//! owned `Chain`; deserialize a `ChainCheckpoint`, restore it with `Chain::from_checkpoint(checkpoint, target)`, and pass the resulting `Chain` plus the target,
//! proposal, and RNG to `Sampler::new`.
//!
//! Trace observable names now reject collisions with the fixed CSV metadata columns
//! (`chain_id`, `step`, `accepted`, `proposed`, and `log_prob`). Rename conflicting observables.
//! `DiscreteProposalRatioError::InvalidForwardWeight` and `InvalidReverseWeight` now
//! retain `weight_sum`; use `..` when matching only the selected weight.
//! References to targets implement `Target`, allowing borrowed `AdditiveTarget` components;
//! remove overlapping downstream implementations for shared references.
//!
//! # Additive target terms
//!
//! Bias potentials, umbrella-sampling weights, softened constraints, auxiliary
//! energy/action terms, externally supplied learned regularizer terms, and
//! other target modifiers should be sampled as part of the target distribution,
//! not applied as ad hoc rejection filters after a proposal has been generated.
//! Use [`AdditiveTarget`] when model and bias terms are easiest to express as
//! separate log-weight components.  The crate treats learned regularizers as
//! already supplied log-weight terms; it does not train learned energies or
//! learned proposal policies.
//!
//! If a downstream model is written in action form, implement each component
//! with the same sign convention: return `-S_component(state)`.  Then the
//! acceptance calculation uses the combined action delta naturally:
//!
//! ```text
//! log pi(y) - log pi(x) = -(Delta S_model + Delta S_bias)
//! ```
//!
//! The Hastings correction remains independent and is still supplied through
//! [`Proposal::log_q_ratio`], [`ProposalMut::log_q_ratio`], or
//! [`DelayedProposal::log_q_ratio`]:
//!
//! ```text
//! log_alpha = -(Delta S_model + Delta S_bias) + log q(x | y) - log q(y | x)
//! ```
//!
//! # Numerical semantics
//!
//! The core Metropolis-Hastings acceptance calculation is performed in log
//! space using `f64`.  Domain-specific code may use exact arithmetic internally
//! for predicates or invariant checks, but targets and proposal ratios cross the
//! crate boundary as log weights:
//!
//! - finite values represent unnormalized log probability mass/density
//! - `f64::NEG_INFINITY` represents an impossible or zero-probability state
//! - `NaN` log-probabilities and log proposal ratios are rejected with
//!   [`McmcError`]
//! - `+∞` log-probabilities and log proposal ratios are rejected with
//!   [`McmcError`]
//! - acceptance ratios that become `NaN` during arithmetic, such as
//!   `-∞ - (-∞)`, are treated as rejection
//!
//! # Long runs and parallelism
//!
//! Sampling runs synchronously on the calling thread. Run independent chains
//! in parallel by giving each worker its own chain, proposal state, and RNG
//! stream. Rust's [`Send`] and [`Sync`] requirements follow what crosses the thread
//! boundary. A target shared by reference across workers must be [`Sync`].
//! Each worker can also construct its own target locally.
//! The caller chooses the RNG streams and owns worker completion.
//!
//! Buffered observing methods return a [`SampleBuffer`], which stores one output
//! per retained step. For production runs that need summaries rather than every
//! measurement, use the `*_observing_into` and
//! `*_observing_into_with_thinning` sampler methods to stream directly into a
//! [`TryAccumulator`]. [`OnlineStats`] retains O(1) state, while
//! [`BinningAnalysis`] retains an O(log n) hierarchy without storing all
//! samples. Samplers also provide
//! `*_with_thinning` variants to collect cloned states or measurements only
//! every k-th completed step while still advancing the chain on every step.
//! Parse raw positive intervals once with [`ThinningInterval::new`], then pass
//! the proof-bearing interval to any thinned method. Thinning restarts at each
//! call: the retained step numbers are relative to that call, not the chain's
//! cumulative counters.
//! For workflows that choose the next step budget from the updated state, use
//! [`Sampler::run_chunk`], [`Sampler::run_mut_chunk`], or
//! [`Sampler::run_delayed_chunk`].  They run the next chunk on the same RNG
//! stream and return a checkpoint-compatible view containing the current state
//! and counters. Async applications can run long chunks on a blocking worker.
//! Check for cancellation between chunks and size the chunks for the response time you need.
//!
//! # Resumable chunked runs
//!
//! Chunked runs return a [`ChainCheckpoint`] that borrows the current state and
//! carries the updated counters. Use it to inspect the result and choose the next
//! chunk length. Reusing the same [`Sampler`] keeps the proposal and RNG in use,
//! so successive chunks reproduce the corresponding one-shot run. For an exact
//! restart from a saved checkpoint, retain the RNG and any mutable proposal
//! state separately.
//!
//! Measurements stay on the caller side: keep domain-specific statistics in your
//! own buffers and accumulate them across chunks rather than having the sampler
//! own a measurement buffer.  The delayed observing variant
//! [`Sampler::run_delayed_chunk_observing`] hands each step's [`DelayedStep`]
//! telemetry and post-step state to a callback while still returning the
//! continuation, so the chain keeps ownership of the accept/reject draw and
//! counters.  Between chunks a caller can size the next chunk from the current
//! state and stop on an elapsed-time budget.
//!
//! The example uses the never type `!` for the infallible proposal hooks.
//!
//! ```
//! use markov_chain_monte_carlo::prelude::delayed::*;
//! use rand::{Rng, SeedableRng, rngs::StdRng};
//!
//! # struct Flat;
//! # impl Target<i32> for Flat {
//! #     fn log_prob(&self, _: &i32) -> f64 { 0.0 }
//! # }
//! # struct Toggle;
//! # impl DelayedProposal<i32> for Toggle {
//! #     type Plan = i32;
//! #     type Info = i32;
//! #     type Error = !;
//! #     fn propose_plan<R: Rng + ?Sized>(&mut self, state: &i32, _: &mut R) -> Result<Option<i32>, Self::Error> { Ok(Some(1 - 2 * *state)) }
//! #     fn proposed_log_prob<T: Target<i32> + ?Sized>(&self, s: &i32, p: &i32, t: &T) -> Result<f64, Self::Error> { Ok(t.log_prob(&(*s + *p))) }
//! #     fn info(&self, plan: &i32) -> i32 { *plan }
//! #     fn commit<R: Rng + ?Sized>(&mut self, s: &mut i32, p: i32, _: &mut R) -> Result<(), Self::Error> { *s += p; Ok(()) }
//! # }
//! let mut rng = StdRng::seed_from_u64(42);
//! let mut proposal = Toggle;
//! let mut sampler = Sampler::from_state(0, &Flat, &mut proposal, &mut rng)
//!     .map_err(DelayedStepError::Mcmc)?;
//!
//! // Domain-specific measurements stay outside the generic sampler.
//! let mut samples: Vec<i32> = Vec::new();
//! let mut next_chunk = 4;
//!
//! for _ in 0..3 {
//!     let continuation = sampler.run_delayed_chunk_observing(next_chunk, |_step, state| {
//!         samples.push(*state);
//!     })?;
//!     // Size the next chunk from the updated state and resume on the same RNG
//!     // stream.  A real caller can also break here on an elapsed-time budget.
//!     next_chunk = usize::try_from(**continuation.state()).unwrap_or(1).max(1);
//! }
//!
//! assert_eq!(sampler.chain_ref().total_steps(), samples.len());
//! # Ok::<(), DelayedStepError<!>>(())
//! ```
//!
//! # Proposal validation
//!
//! The [`verify_detailed_balance`] family of helpers gives proposal authors a
//! test-facing diagnostic for representative discrete transitions.  Use
//! [`verify_detailed_balance`] for by-value [`Proposal`] implementations,
//! [`verify_detailed_balance_mut`] for rollback-based [`ProposalMut`]
//! implementations, and [`verify_detailed_balance_delayed`] for
//! [`DelayedProposal`] plans.  The companion batch helpers collect all
//! per-transition failures in a [`DetailedBalanceBatchReport`], which is useful
//! when checking a small graph, move table, or list of local states.
//!
//! These helpers are empirical diagnostics for exact endpoint hits, not a proof
//! of ergodicity or convergence.  They are intended for tests, examples, and
//! proposal-development checks over discrete or otherwise exactly comparable
//! states.
//!
//! For continuous proposals, use [`verify_proposal_density`] to compare the
//! reported Hastings ratio with independent forward/reverse log densities,
//! and [`verify_proposal_bins`] to compare sampled bin masses with reference
//! probabilities. These checks do not require exact endpoint hits. Bin checks
//! require independent draws from a fixed kernel, not correlated chain output.
//!
//! # Checkpoint serialization
//!
//! Enable the optional `serde` feature to serialize [`Chain<S>`] checkpoints
//! when `S` implements serde's traits.  Restore checkpoint data with
//! [`Chain::from_checkpoint`] so the cached log-probability is recomputed from
//! the target used for resumed sampling. Serializing a [`Sampler`] produces the
//! same canonical checkpoint shape and deliberately excludes its target,
//! proposal, and RNG handles; reconstruct those caller-owned components for a
//! portable resume.
//!
//! Store completed [`Step<I>`] records separately when retaining a history.
//! The outcome determines the fields. Only an accepted step carries a new
//! score. Both concrete outcomes require metadata, and a no-proposal step
//! distinguishes absent metadata from a present unit value. Use a decoder
//! that preserves `u64` integers for the exact log and weight bits.
//! A [`DiscreteProposalRatio`] in the metadata restores both checked endpoints.
//! Custom fields in `I` use their own serde implementations.
//!
//! ```
//! # #[derive(Debug)]
//! # enum ExampleError {
//! #     Mcmc(markov_chain_monte_carlo::McmcError),
//! #     Json(serde_json::Error),
//! # }
//! # impl From<markov_chain_monte_carlo::McmcError> for ExampleError {
//! #     fn from(err: markov_chain_monte_carlo::McmcError) -> Self { Self::Mcmc(err) }
//! # }
//! # impl From<serde_json::Error> for ExampleError {
//! #     fn from(err: serde_json::Error) -> Self { Self::Json(err) }
//! # }
//! # #[cfg(feature = "serde")] {
//! use approx::assert_relative_eq;
//! use markov_chain_monte_carlo::prelude::*;
//!
//! struct Normal;
//! impl Target<f64> for Normal {
//!     fn log_prob(&self, state: &f64) -> f64 { -0.5 * state * state }
//! }
//!
//! let chain = Chain::new(1.0, &Normal)?;
//! let checkpoint = chain.checkpoint();
//! let checkpoint = serde_json::to_string(&checkpoint)?;
//! let checkpoint: ChainCheckpoint<f64> = serde_json::from_str(&checkpoint)?;
//! let restored = Chain::from_checkpoint(checkpoint, &Normal)?;
//! assert_relative_eq!(
//!     restored.log_prob(),
//!     Normal.log_prob(restored.state()),
//!     epsilon = 1e-12
//! );
//! # }
//! # Ok::<(), ExampleError>(())
//! ```
//!
//! # In-place mutation with rollback
//!
//! For state spaces where cloning is expensive, use [`ProposalMut`] with
//! [`Chain::step_mut`].  The proposal mutates the state in place and returns
//! a small undo token for rollback on rejection. Each completed step returns
//! [`Step`] telemetry containing the proposal's [`ProposalMut::Info`], outcome,
//! and acceptance numerics:
//!
//! ```
//! use markov_chain_monte_carlo::prelude::in_place::*;
//! use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
//!
//! /// A lattice of spins (not Clone — only mutated in place).
//! struct SpinChain { spins: Vec<i8> }
//!
//! /// Energy = −Σ s_i · s_{i+1}  (1-D Ising, no field).
//! struct Ising;
//! impl Target<SpinChain> for Ising {
//!     fn log_prob(&self, state: &SpinChain) -> f64 {
//!         let s = &state.spins;
//!         let energy: f64 = s.windows(2)
//!             .map(|w| -f64::from(w[0]) * f64::from(w[1]))
//!             .sum();
//!         -energy  // log_prob = −E  (T = 1)
//!     }
//! }
//!
//! /// Flip one random spin; undo token is the site index.
//! struct SpinFlip;
//! impl ProposalMut<SpinChain> for SpinFlip {
//!     type Undo = usize;
//!     type Info = usize;
//!     fn propose_mut<R: Rng + ?Sized>(&mut self, state: &mut SpinChain, rng: &mut R) -> Option<usize> {
//!         if state.spins.is_empty() { return None; }
//!         let idx = rng.random_range(0..state.spins.len());
//!         state.spins[idx] *= -1;
//!         Some(idx)
//!     }
//!     fn info(&self, _state: &SpinChain, idx: &usize) -> usize { *idx }
//!     fn undo(&mut self, state: &mut SpinChain, idx: usize) {
//!         state.spins[idx] *= -1;  // flipping twice = identity
//!     }
//! }
//!
//! fn main() -> Result<(), McmcError> {
//!     let mut rng = StdRng::seed_from_u64(42);
//!     let state = SpinChain { spins: vec![1; 20] };
//!     let mut chain = Chain::new(state, &Ising)?;
//!     let mut proposal = SpinFlip;
//!
//!     for _ in 0..1000 {
//!         let _ = chain.step_mut(&Ising, &mut proposal, &mut rng)?;
//!     }
//!
//!     assert!(chain.acceptance_rate() > 0.0);
//!     Ok(())
//! }
//! ```
//!
//! For bulk in-place sampling, use [`Sampler::run_mut`] instead.
//!
//! # Delayed commit proposals
//!
//! Use [`DelayedProposal`] with [`Chain::step_delayed`] when a proposal can
//! plan and score a move before mutating the state, then commit only after the
//! Metropolis-Hastings decision accepts it.
//!
//! The plan should describe a concrete transition, such as a move kind plus the
//! local site or handle needed to apply it.  If no valid site can be selected,
//! return `Ok(None)` from [`DelayedProposal::propose_plan`]; that is an ordinary
//! rejection, while [`DelayedProposal::commit`] errors are reserved for
//! exceptional failures applying an already accepted concrete move.
//!
//! Delayed steps return [`DelayedStep`] telemetry with a [`StepOutcome`].  Use
//! [`Step::rejection_reason`] when you only need rejected-step categories.
//! Implement
//! [`DelayedProposal::no_plan_info`] when a no-plan self-loop should still
//! report proposal-family metadata. To retain the concrete plan's metadata
//! when scoring, validation or commit fails, use
//! [`Sampler::step_delayed_with_error_info`] or
//! [`Sampler::step_delayed_checked_with_error_info`]. Match the original
//! error through [`DelayedStepFailure::error`] or move both fields out with
//! [`DelayedStepFailure::into_parts`]. Errors before a plan exists carry no metadata.
//!
//! Use [`DiscreteProposalRatio`] when a delayed combinatorial proposal chooses
//! a move family and then samples uniformly among that family's valid concrete
//! sites. When family selection uses relative weights, pass both the selected
//! family's weight and the sum of all family weights at each endpoint; those
//! state-dependent normalizers are part of the Hastings correction.
//!
//! ```
//! use core::convert::Infallible;
//! use markov_chain_monte_carlo::prelude::delayed::*;
//! use rand::{Rng, SeedableRng, rngs::StdRng};
//!
//! struct TargetLine;
//! impl Target<i32> for TargetLine {
//!     fn log_prob(&self, state: &i32) -> f64 {
//!         -f64::from(state.abs())
//!     }
//! }
//!
//! // Applying this proposal twice returns to the original state, so its default symmetric Hastings correction is valid.
//! struct ReflectAcrossMinusHalf;
//! impl DelayedProposal<i32> for ReflectAcrossMinusHalf {
//!     type Plan = i32;
//!     type Info = i32;
//!     type Error = Infallible;
//!
//!     fn propose_plan<R: Rng + ?Sized>(
//!         &mut self,
//!         state: &i32,
//!         _rng: &mut R,
//!     ) -> Result<Option<i32>, Self::Error> {
//!         Ok(Some(-1 - 2 * *state))
//!     }
//!
//!     fn proposed_log_prob<T: Target<i32> + ?Sized>(
//!         &self,
//!         state: &i32,
//!         plan: &i32,
//!         target: &T,
//!     ) -> Result<f64, Self::Error> {
//!         Ok(target.log_prob(&(*state + *plan)))
//!     }
//!
//!     fn info(&self, plan: &i32) -> i32 {
//!         *plan
//!     }
//!
//!     fn commit<R: Rng + ?Sized>(
//!         &mut self,
//!         state: &mut i32,
//!         plan: i32,
//!         _rng: &mut R,
//!     ) -> Result<(), Self::Error> {
//!         *state += plan;
//!         Ok(())
//!     }
//! }
//!
//! # #[derive(Debug)]
//! # enum ExampleError {
//! #     Step(DelayedStepError<Infallible>),
//! #     Json(serde_json::Error),
//! # }
//! # impl From<DelayedStepError<Infallible>> for ExampleError {
//! #     fn from(err: DelayedStepError<Infallible>) -> Self { Self::Step(err) }
//! # }
//! # impl From<serde_json::Error> for ExampleError {
//! #     fn from(err: serde_json::Error) -> Self { Self::Json(err) }
//! # }
//! # fn main() -> Result<(), ExampleError> {
//!     let target = TargetLine;
//!     let mut proposal = ReflectAcrossMinusHalf;
//!     let mut rng = StdRng::seed_from_u64(42);
//!     let mut chain = Chain::new(-1, &target).map_err(DelayedStepError::Mcmc)?;
//!
//!     let step = chain.step_delayed(&target, &mut proposal, &mut rng)?;
//!     assert_eq!(step.outcome(), StepOutcome::Accepted);
//!     assert_eq!(*chain.state(), 0);
//!
//!     // Keep attempt reporting outside the transition itself.
//!     match chain.step_delayed_with_error_info(&target, &mut proposal, &mut rng) {
//!         Ok(completed) => {
//!             # #[cfg(feature = "serde")] {
//!             let json = serde_json::to_vec(&completed)?;
//!             let restored: DelayedStep<i32> = serde_json::from_slice(&json)?;
//!             assert_eq!(completed, restored);
//!             # }
//!         }
//!         Err(failure) => {
//!             let (error, plan_info) = failure.into_parts();
//!             eprintln!("delayed step failed with plan {plan_info:?}");
//!             return Err(error.into());
//!         }
//!     }
//! #     Ok(())
//! # }
//! ```
//!
//! # Ergonomic sampling with [`Sampler`]
//!
//! [`Sampler`] bundles a chain with its target, proposal, and RNG so you
//! don't have to pass them on every step:
//!
//! ```
//! use markov_chain_monte_carlo::prelude::by_value::*;
//! use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
//!
//! # #[derive(Clone)] struct Scalar(f64);
//! # struct Normal;
//! # impl Target<Scalar> for Normal {
//! #     fn log_prob(&self, s: &Scalar) -> f64 { -0.5 * s.0 * s.0 }
//! # }
//! # struct Walk;
//! # impl Proposal<Scalar> for Walk {
//! #     fn propose<R: Rng + ?Sized>(&self, c: &Scalar, r: &mut R) -> Scalar {
//! #         Scalar(c.0 + r.random_range(-1.0..1.0))
//! #     }
//! # }
//! let mut rng = StdRng::seed_from_u64(42);
//! let mut sampler = Sampler::from_state(Scalar(0.0), &Normal, &Walk, &mut rng)?;
//!
//! // Burn-in
//! sampler.run(1000)?;
//! sampler.reset_counters();
//!
//! // Production
//! sampler.run(10_000)?;
//! assert!(sampler.chain_ref().acceptance_rate() > 0.0);
//! # Ok::<(), McmcError>(())
//! ```
//!
//! # Observables and measurements
//!
//! Use [`Observable`] or a closure with [`Sampler::run_observing`] to compute
//! derived quantities during sampling without storing full state histories:
//!
//! ```
//! use markov_chain_monte_carlo::prelude::by_value::*;
//! use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
//!
//! # #[derive(Clone)] struct Scalar(f64);
//! # struct Normal;
//! # impl Target<Scalar> for Normal {
//! #     fn log_prob(&self, s: &Scalar) -> f64 { -0.5 * s.0 * s.0 }
//! # }
//! # struct Walk;
//! # impl Proposal<Scalar> for Walk {
//! #     fn propose<R: Rng + ?Sized>(&self, c: &Scalar, r: &mut R) -> Scalar {
//! #         Scalar(c.0 + r.random_range(-1.0..1.0))
//! #     }
//! # }
//! let mut rng = StdRng::seed_from_u64(42);
//! let mut sampler = Sampler::from_state(Scalar(0.0), &Normal, &Walk, &mut rng)?;
//! let mut energy = |state: &Scalar| 0.5 * state.0 * state.0;
//!
//! let samples: SampleBuffer<f64> = sampler.run_observing(256, &mut energy)?;
//! assert_eq!(samples.len(), 256);
//! # Ok::<(), McmcError>(())
//! ```
//!
//! # Recorded-trace diagnostics
//!
//! Use [`TraceRecorder`] to retain numeric observables, including rejected steps
//! and no-proposal self-loops. Select one chain and named column with
//! [`Trace::observable_values`]; it preserves insertion order and leaves warmup
//! removal and regular sample spacing to the caller. The [`SplitRhat`] example
//! shows how to collect comparable named columns from several original chains.
//!
//! [`Autocorrelation::estimate`] and [`Autocorrelation::integrated_time`] produce
//! a scalar correlation-time summary. Its
//! [`effective_sample_size`](IntegratedAutocorrelationTime::effective_sample_size)
//! method reports single-chain mean ESS, and
//! [`effective_sample_size_per_second`](IntegratedAutocorrelationTime::effective_sample_size_per_second)
//! divides by a caller-measured duration covering the analyzed workload.
//! Keep independent chains separate for ACF and ESS; pass borrowed per-chain
//! slices to [`SplitRhat::estimate`] for classical split R-hat or
//! [`RankNormalizedSplitRhat::estimate`] for its rank-normalized component.
//! [`CombinedRhat::estimate`] preserves both rank-normalized and folded components
//! and returns their maximum only when both are available.
//! [`EssEstimate::estimate`] incorporates between-half information for raw mean,
//! rank-normalized bulk, or quantile-indicator ESS. [`TailEss`] retains both
//! 0.05/0.95 components and their available minimum. Relative ESS uses retained
//! split counts; [`DiagnosticTiming`] checks original workload counts for rates.
//! [`MeanMcse`] uses raw mean ESS and original-draw variance; [`QuantileMcse`]
//! uses beta/order-statistic bounds. Both report original-unit uncertainty in
//! estimated summaries, distinct from target spread and blocked binning errors.
//!
//! For several metrics on the same chains, [`MultiChainDiagnostics::new`]
//! shares rank-normalized scores between R-hat and bulk ESS and reuses ESS
//! for mean and quantile MCSE. [`QuantileDiagnostics`] preserves a successful
//! indicator ESS even when the MCSE interval collapses.
//!
//! These estimators and their error types are available in the shared [`prelude`]
//! with default features. They do not depend on the optional `serde` checkpoint
//! feature. Read the linked estimator contracts for minimum lengths, truncation,
//! degenerate inputs, and finite-variance assumptions. A successful estimate is
//! not a convergence certificate; classical split R-hat is not rank-normalized
//! or folded. Use [`FoldedRankNormalizedSplitRhat`] for the scale-sensitive component;
//! single-chain mean ESS is not bulk or tail ESS.
//!
//! # Streaming statistics
//!
//! Use [`OnlineStats`] for Welford mean and variance updates, and
//! [`BinningAnalysis`] for autocorrelation-aware standard-error estimates:
//!
//! ```
//! use markov_chain_monte_carlo::prelude::*;
//!
//! let mut energy = OnlineStats::new();
//! energy.try_extend([1.0, 2.0, 3.0, 4.0])?;
//!
//! assert_eq!(energy.mean(), Some(2.5));
//!
//! let mut bins = BinningAnalysis::new();
//! bins.try_extend([1.0, 2.0, 3.0, 4.0])?;
//! assert!(bins.standard_error().is_some());
//! # Ok::<(), StatisticsError>(())
//! ```
//!
//! `Sampler` can also stream observations directly into these accumulators:
//!
//! ```
//! use core::convert::Infallible;
//! use markov_chain_monte_carlo::prelude::by_value::*;
//! use markov_chain_monte_carlo::prelude::{OnlineStats, StatisticsError};
//! use rand::{Rng, SeedableRng, rngs::StdRng};
//!
//! # struct T;
//! # impl Target<f64> for T { fn log_prob(&self, x: &f64) -> f64 { -0.5 * x * x } }
//! # struct P;
//! # impl Proposal<f64> for P {
//! #     fn propose<R: Rng + ?Sized>(&self, current: &f64, _rng: &mut R) -> f64 {
//! #         -*current
//! #     }
//! # }
//! let mut rng = StdRng::seed_from_u64(42);
//! let mut sampler = Sampler::from_state(0.0, &T, &P, &mut rng)
//!     .map_err(ObservedStreamError::Step)?;
//! let mut coordinate = |state: &f64| *state;
//! let mut stats = OnlineStats::new();
//!
//! sampler.run_observing_into(4, &mut coordinate, &mut stats)?;
//! assert_eq!(stats.count(), 4);
//! # Ok::<(), ObservedStreamError<McmcError, Infallible, StatisticsError>>(())
//! ```

// Keep implementation modules private; only the explicit re-exports below
// form the public API, leaving shared arithmetic helpers internal.
mod adaptive;
mod autocorrelation;
#[cfg(feature = "benchmarks")]
mod benchmarks;
mod chain;
mod continuous_testing;
mod convergence;
mod diagnostics;
mod error;
mod ess;
mod numerics;
mod observable;
mod ranks;
mod sampler;
mod statistics;
mod testing;
mod traits;

pub use adaptive::{AdaptiveScale, AdaptiveScaleError, TunableProposal};
pub use autocorrelation::{
    Autocorrelation, AutocorrelationError, EssRateError, IntegratedAutocorrelationTime,
};
#[cfg(feature = "benchmarks")]
pub use benchmarks::BenchmarkTarget;
pub use chain::{
    Chain, ChainCheckpoint, DelayedAttemptResult, DelayedStep, DelayedStepError,
    DelayedStepFailure, Step, StepOutcome, StepRejectionReason,
};
pub use continuous_testing::{
    ProposalBinsError, ProposalBinsReport, ProposalDensityError, ProposalDensityReport,
    verify_proposal_bins, verify_proposal_density,
};
pub use convergence::{
    CombinedRhat, FoldedRankNormalizedSplitRhat, RankNormalizedSplitRhat, SplitRhat, SplitRhatError,
};
pub use diagnostics::{ChainId, Trace, TraceError, TraceRecord, TraceRecorder, TraceStepOutcome};
pub use error::{DelayedCommitLogProbMismatch, McmcError};
pub use ess::{
    DiagnosticTiming, DiagnosticTimingError, EssEstimate, EssEstimator, MeanMcse, MonteCarloError,
    MultiChainDiagnostics, QuantileDiagnostics, QuantileMcse, TailEss,
};
pub use observable::{
    Observable, ObservedStepError, ObservedStreamError, SampleBuffer, TryAccumulator, TryObservable,
};
pub use ranks::{PooledRankError, PooledRanks};
pub use sampler::{
    InvalidThinningInterval, ObservedDelayedIntoRunResult, ObservedDelayedStep,
    ObservedDelayedStepResult, ObservedIntoRunResult, ObservedMutStep, ObservedStep, Sampler,
    ThinningInterval, TryObservedDelayedIntoRunResult, TryObservedDelayedRunResult,
    TryObservedDelayedStepResult, TryObservedIntoRunResult, TryObservedMutStepResult,
    TryObservedRunResult, TryObservedStepResult, TryThinnedObservedRunResult,
};
pub use statistics::{BinningAnalysis, BinningEstimate, OnlineStats, StatisticsError};
pub use testing::{
    DetailedBalanceBatchReport, DetailedBalanceConfig, DetailedBalanceDelayedTransition,
    DetailedBalanceDirection, DetailedBalanceError, DetailedBalanceFailure, DetailedBalanceReport,
    DetailedBalanceState, verify_detailed_balance, verify_detailed_balance_delayed,
    verify_detailed_balance_delayed_many, verify_detailed_balance_many,
    verify_detailed_balance_mut, verify_detailed_balance_mut_many,
};
pub use traits::{
    AdditiveTarget, DelayedProposal, DiscreteProposalEndpoint, DiscreteProposalRatio,
    DiscreteProposalRatioError, Proposal, ProposalMut, Target,
};

/// Convenience re-exports for common usage.
///
/// The top-level prelude contains the shared sampling foundation, observable
/// statistics, and reusable trace diagnostics, including [`TraceRecorder`],
/// [`Autocorrelation`], [`SplitRhat`], [`RankNormalizedSplitRhat`],
/// [`FoldedRankNormalizedSplitRhat`], [`CombinedRhat`], [`EssEstimate`],
/// [`TailEss`], [`MeanMcse`], [`QuantileMcse`], [`DiagnosticTiming`], and [`PooledRanks`].
/// Integrated-time summaries also expose
/// [ESS](IntegratedAutocorrelationTime::effective_sample_size) and
/// [measured ESS rates](IntegratedAutocorrelationTime::effective_sample_size_per_second):
///
/// ```
/// use markov_chain_monte_carlo::prelude::*;
///
/// fn accepts_target<T: Target<f64>>(_: &T) {}
/// fn accepts_stats(_: OnlineStats, _: BinningAnalysis) {}
/// fn accepts_stream_result(_: ObservedIntoRunResult<McmcError, StatisticsError>) {}
/// fn accepts_trace(_: TraceRecorder, _: TraceError) {}
///
/// let acf: Autocorrelation = Autocorrelation::estimate(&[1.0, 2.0, 3.0, 4.0], 3)?;
/// let time: IntegratedAutocorrelationTime = acf.integrated_time()?;
/// assert_eq!(time.window(), 1);
/// assert!((time.effective_sample_size() - 8.0 / 3.0).abs() < 1e-14);
/// # Ok::<(), AutocorrelationError>(())
/// ```
///
/// Trace recording and scalar analysis apply to every proposal workflow.
/// Import these shared diagnostics alongside the chosen workflow prelude.
///
/// Workflow-specific preludes are available when tests, examples, or
/// benchmarks should import only one proposal API.  Modules that exercise
/// several workflows can import shared types from the top-level prelude and
/// individual proposal traits from workflow preludes:
///
/// ```
/// use markov_chain_monte_carlo::prelude::{Chain, Sampler, Target};
/// use markov_chain_monte_carlo::prelude::by_value::Proposal;
/// use markov_chain_monte_carlo::prelude::delayed as delayed_prelude;
/// use markov_chain_monte_carlo::prelude::in_place as in_place_prelude;
/// use markov_chain_monte_carlo::prelude::testing as testing_prelude;
///
/// fn needs_by_value<T: Target<f64>, P: Proposal<f64>>(_: &T, _: &P) {}
/// fn accepts_chain(_: &Chain<f64>) {}
/// fn accepts_sampler<T, P, R: ?Sized>(_: &Sampler<'_, f64, T, P, R>) {}
/// fn needs_in_place<
///     T: in_place_prelude::Target<f64>,
///     P: in_place_prelude::ProposalMut<f64>,
/// >(_: &T, _: &P) {}
/// fn needs_delayed<
///     T: delayed_prelude::Target<f64>,
///     P: delayed_prelude::DelayedProposal<f64>,
/// >(_: &T, _: &P) {}
/// fn needs_testing<T: testing_prelude::Target<f64>>(_: &T) {}
/// let _: Option<testing_prelude::DetailedBalanceConfig> = None;
/// ```
pub mod prelude {
    pub use crate::{
        AdaptiveScale, AdaptiveScaleError, AdditiveTarget, Autocorrelation, AutocorrelationError,
        BinningAnalysis, BinningEstimate, Chain, ChainCheckpoint, ChainId, CombinedRhat,
        DelayedCommitLogProbMismatch, DiagnosticTiming, DiagnosticTimingError, EssEstimate,
        EssEstimator, EssRateError, FoldedRankNormalizedSplitRhat, IntegratedAutocorrelationTime,
        InvalidThinningInterval, McmcError, MeanMcse, MonteCarloError, MultiChainDiagnostics,
        Observable, ObservedIntoRunResult, ObservedStepError, ObservedStreamError, OnlineStats,
        PooledRankError, PooledRanks, QuantileDiagnostics, QuantileMcse, RankNormalizedSplitRhat,
        SampleBuffer, Sampler, SplitRhat, SplitRhatError, StatisticsError, TailEss, Target,
        ThinningInterval, Trace, TraceError, TraceRecord, TraceRecorder, TraceStepOutcome,
        TryAccumulator, TryObservable, TryObservedIntoRunResult, TryThinnedObservedRunResult,
        TunableProposal,
    };

    /// Prelude for by-value proposals.
    ///
    /// This imports the shared sampling types plus [`crate::Proposal`], without
    /// importing the in-place or delayed proposal traits.
    pub mod by_value {
        pub use crate::{
            AdditiveTarget, Chain, ChainCheckpoint, DiscreteProposalEndpoint,
            DiscreteProposalRatio, DiscreteProposalRatioError, InvalidThinningInterval, McmcError,
            Observable, ObservedIntoRunResult, ObservedStep, ObservedStepError,
            ObservedStreamError, Proposal, SampleBuffer, Sampler, Step, StepOutcome,
            StepRejectionReason, Target, ThinningInterval, TryAccumulator, TryObservable,
            TryObservedIntoRunResult, TryObservedRunResult, TryObservedStepResult,
            TryThinnedObservedRunResult,
        };
    }

    /// Prelude for in-place proposals with rollback.
    ///
    /// This imports the shared sampling types, [`crate::ProposalMut`], and
    /// structured [`crate::Step`] telemetry without importing the by-value or
    /// delayed proposal traits.
    pub mod in_place {
        pub use crate::{
            AdditiveTarget, Chain, ChainCheckpoint, DiscreteProposalEndpoint,
            DiscreteProposalRatio, DiscreteProposalRatioError, InvalidThinningInterval, McmcError,
            Observable, ObservedIntoRunResult, ObservedMutStep, ObservedStepError,
            ObservedStreamError, ProposalMut, SampleBuffer, Sampler, Step, StepOutcome,
            StepRejectionReason, Target, ThinningInterval, TryAccumulator, TryObservable,
            TryObservedIntoRunResult, TryObservedMutStepResult, TryObservedRunResult,
            TryThinnedObservedRunResult,
        };
    }

    /// Prelude for delayed-commit proposals.
    ///
    /// This imports the shared sampling types plus delayed-step telemetry and
    /// errors, without importing the by-value or in-place proposal traits.
    pub mod delayed {
        pub use crate::{
            AdditiveTarget, Chain, ChainCheckpoint, DelayedAttemptResult,
            DelayedCommitLogProbMismatch, DelayedProposal, DelayedStep, DelayedStepError,
            DelayedStepFailure, DiscreteProposalEndpoint, DiscreteProposalRatio,
            DiscreteProposalRatioError, InvalidThinningInterval, McmcError, Observable,
            ObservedDelayedIntoRunResult, ObservedDelayedStep, ObservedDelayedStepResult,
            ObservedStepError, ObservedStreamError, SampleBuffer, Sampler, StepOutcome,
            StepRejectionReason, Target, ThinningInterval, TryAccumulator, TryObservable,
            TryObservedDelayedIntoRunResult, TryObservedDelayedRunResult,
            TryObservedDelayedStepResult, TryThinnedObservedRunResult,
        };
    }

    /// Prelude for proposal validation and detailed-balance diagnostics.
    ///
    /// This imports the target and proposal traits plus the public
    /// [`crate::verify_detailed_balance`] helpers, without importing sampler
    /// execution types.  Use this prelude in tests, examples, and benchmarks
    /// that validate proposal kernels with [`crate::DetailedBalanceConfig`] and
    /// inspect [`crate::DetailedBalanceReport`] values, or use
    /// [`crate::verify_proposal_density`] and [`crate::verify_proposal_bins`]
    /// for continuous proposals. These diagnostic exports are available without
    /// enabling optional Cargo features.
    pub mod testing {
        pub use crate::{
            AdditiveTarget, DelayedProposal, DetailedBalanceBatchReport, DetailedBalanceConfig,
            DetailedBalanceDelayedTransition, DetailedBalanceDirection, DetailedBalanceError,
            DetailedBalanceFailure, DetailedBalanceReport, DetailedBalanceState,
            DiscreteProposalEndpoint, DiscreteProposalRatio, DiscreteProposalRatioError, Proposal,
            ProposalBinsError, ProposalBinsReport, ProposalDensityError, ProposalDensityReport,
            ProposalMut, Target, verify_detailed_balance, verify_detailed_balance_delayed,
            verify_detailed_balance_delayed_many, verify_detailed_balance_many,
            verify_detailed_balance_mut, verify_detailed_balance_mut_many, verify_proposal_bins,
            verify_proposal_density,
        };
    }
}

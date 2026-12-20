use std::error::Error;

fn production_diagnostics() {
    // ruleid: mcmc.rust.no-stdio-diagnostics-in-src
    println!("debug");
    // ruleid: mcmc.rust.no-stdio-diagnostics-in-src
    eprintln!("debug");
}

fn nonfinite_defaults(value: Option<f64>) -> f64 {
    // ruleid: mcmc.rust.no-nonfinite-unwrap-defaults
    value.unwrap_or(f64::NAN)
}

fn panics(value: Option<u8>) -> u8 {
    // ruleid: mcmc.rust.no-production-unwrap-panic
    value.unwrap()
}

fn expects(value: Option<u8>) -> u8 {
    // ruleid: mcmc.rust.no-production-unwrap-panic
    value.expect("present")
}

fn raw_panic() {
    // ruleid: mcmc.rust.no-production-unwrap-panic
    panic!("boom");
}

pub struct InvariantType;

impl InvariantType {
    // ruleid: mcmc.rust.no-public-unchecked-apis
    pub fn new_unchecked() -> Self {
        Self
    }

    // ruleid: mcmc.rust.no-public-unit-validators
    pub fn validate_positive(value: usize) -> Result<(), ()> {
        if value == 0 { Err(()) } else { Ok(()) }
    }
}

pub struct OnlineStats;
pub struct BinningAnalysis;

impl OnlineStats {
    // ruleid: mcmc.rust.no-infallible-statistics-f64-ingestion
    pub fn push(&mut self, sample: f64) {
        let _ = sample;
    }
}

// ruleid: mcmc.rust.no-infallible-statistics-f64-ingestion
impl Extend<f64> for BinningAnalysis {
    fn extend<T: IntoIterator<Item = f64>>(&mut self, iter: T) {
        for sample in iter {
            let _ = sample;
        }
    }
}

// ruleid: mcmc.rust.no-infallible-statistics-f64-ingestion
impl FromIterator<f64> for OnlineStats {
    fn from_iter<T: IntoIterator<Item = f64>>(iter: T) -> Self {
        for sample in iter {
            let _ = sample;
        }
        Self
    }
}

pub struct DetailedBalanceConfig {
    // ruleid: mcmc.rust.invariant-fields-use-refined-types
    samples: usize,
    // ruleid: mcmc.rust.invariant-fields-use-refined-types
    min_hits: usize,
}

pub struct DiscreteProposalRatio {
    // ruleid: mcmc.rust.invariant-fields-use-refined-types
    forward_site_count: usize,
}

pub struct Sampler;

impl Sampler {
    // ruleid: mcmc.rust.thinning-interval-parameters-use-refined-type
    pub fn run_with_thinning(&mut self, steps: usize, thin_interval: usize) {
        let _ = (steps, thin_interval);
    }

    // ruleid: mcmc.rust.thinning-interval-parameters-use-refined-type
    pub fn try_run_observing_with_thinning<O>(
        &mut self,
        steps: usize,
        thin_interval: usize,
        observable: &mut O,
    ) {
        let _ = (steps, thin_interval, observable);
    }
}

pub struct ThinningInterval;

impl Sampler {
    // ok: mcmc.rust.thinning-interval-parameters-use-refined-type
    pub fn run_mut_with_thinning(
        &mut self,
        steps: usize,
        thin_interval: ThinningInterval,
    ) {
        let _ = (steps, thin_interval);
    }
}

mod mutable_step {
    pub struct StepOutcome;

    pub struct Step<I> {
        // ruleid: mcmc.rust.step-telemetry-fields-private
        pub outcome: StepOutcome,
        // ruleid: mcmc.rust.step-telemetry-fields-private
        pub info: Option<I>,
        // ruleid: mcmc.rust.step-telemetry-fields-private
        pub log_prob_before: f64,
        // ruleid: mcmc.rust.step-telemetry-fields-private
        pub log_prob_after: Option<f64>,
        // ruleid: mcmc.rust.step-telemetry-fields-private
        pub log_alpha: Option<f64>,
    }
}

mod private_step {
    pub struct StepOutcome;

    pub struct Step<I> {
        // ok: mcmc.rust.step-telemetry-fields-private
        outcome: StepOutcome,
        // ok: mcmc.rust.step-telemetry-fields-private
        info: Option<I>,
        // ok: mcmc.rust.step-telemetry-fields-private
        log_prob_before: f64,
        // ok: mcmc.rust.step-telemetry-fields-private
        log_prob_after: Option<f64>,
        // ok: mcmc.rust.step-telemetry-fields-private
        log_alpha: Option<f64>,
    }
}

// ruleid: mcmc.rust.no-box-dyn-error-in-src
fn erased_error() -> Result<(), Box<dyn Error>> {
    Ok(())
}

// ruleid: mcmc.rust.public-error-enums-non-exhaustive
pub enum MissingNonExhaustiveError {
    InvalidInput,
}

#[derive(Debug)]
// ruleid: mcmc.rust.public-error-enums-non-exhaustive
pub enum DerivedMissingNonExhaustiveError {
    InvalidInput,
}

// ok: mcmc.rust.public-error-enums-non-exhaustive
#[non_exhaustive]
pub enum ExtensibleError {
    InvalidInput,
}

// ruleid: mcmc.rust.no-clippy-allow-lints
#[allow(clippy::cast_precision_loss)]
fn clippy_allow(value: usize) -> f64 {
    value as f64
}

// ruleid: mcmc.rust.expect-requires-reason
#[expect(clippy::cast_precision_loss)]
fn clippy_expect_without_reason(value: usize) -> f64 {
    value as f64
}

// ruleid: mcmc.rust.expect-requires-reason
#[expect(
    clippy::cast_precision_loss,
    // reason = "commented out"
)]
fn multiline_expect_without_reason(value: usize) -> f64 {
    value as f64
}

// ok: mcmc.rust.expect-requires-reason
#[expect(unused_variables, reason /* explanation */ = "intentional")]
fn expect_with_comment_before_equals(unused: usize) {}

// ok: mcmc.rust.expect-requires-reason
#[expect(unused_variables, reason // explanation
    = "intentional")]
fn expect_with_line_comment_before_equals(unused: usize) {}

// ruleid: mcmc.rust.expect-requires-reason
#[expect(unused_variables /* reason = "commented out" */)]
fn expect_with_only_commented_reason(unused: usize) {}

// ruleid: mcmc.rust.expect-requires-reason
#[expect(dead_code /* outer /* inner */ outer */)]
fn expect_with_nested_comment_without_reason() {}

// ok: mcmc.rust.expect-requires-reason
#[expect(dead_code /* outer /* inner */ outer */, reason = "intentional")]
fn expect_with_reason_after_nested_comment() {}

// ok: mcmc.rust.expect-requires-reason
#[expect(dead_code, reason /* outer /* inner */ outer */ = "intentional")]
fn expect_with_nested_comment_before_equals() {}

// ok: mcmc.rust.expect-requires-reason
#[expect(
    clippy::cast_precision_loss,
    reason = "demonstrate a documented outer lint expectation",
)]
fn documented_outer_expect(value: usize) -> f64 {
    value as f64
}

mod inner_expect {
    // ruleid: mcmc.rust.expect-requires-reason
    #![expect(dead_code)]
}

mod multiline_inner_expect {
    // ruleid: mcmc.rust.expect-requires-reason
    #![expect(
        dead_code,
    )]
}

mod documented_inner_expect {
    // ok: mcmc.rust.expect-requires-reason
    #![expect(dead_code, reason = "demonstrate a documented inner lint expectation")]
}

#[cfg(test)]
mod tests {
    #[test]
    fn unwrap_is_ok_in_tests() {
        // ok: mcmc.rust.no-production-unwrap-panic
        Some(1).unwrap();
    }
}

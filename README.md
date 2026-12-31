# markov-chain-monte-carlo

[![DOI](https://badgen.net/badge/DOI/10.5281%2Fzenodo.20033111/blue)](https://doi.org/10.5281/zenodo.20033111)
[![Crates.io](https://badgen.net/crates/v/markov-chain-monte-carlo)](https://crates.io/crates/markov-chain-monte-carlo)
[![Downloads](https://badgen.net/crates/d/markov-chain-monte-carlo)](https://crates.io/crates/markov-chain-monte-carlo)
[![License](https://badgen.net/github/license/acgetchell/markov-chain-monte-carlo)](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/LICENSE)
[![Docs.rs](https://docs.rs/markov-chain-monte-carlo/badge.svg)](https://docs.rs/markov-chain-monte-carlo)
[![CI](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/ci.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/acgetchell/markov-chain-monte-carlo/graph/badge.svg)](https://codecov.io/gh/acgetchell/markov-chain-monte-carlo)
[![rust-clippy analyze](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/rust-clippy.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/rust-clippy.yml)
[![CodeQL](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/codeql.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/codeql.yml)
[![Semgrep](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/semgrep-sarif.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/semgrep-sarif.yml)
[![Audit dependencies](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/audit.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/audit.yml)
[![OSV-Scanner](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/osv.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/osv.yml)
[![Gitleaks](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/gitleaks.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/gitleaks.yml)
[![zizmor](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/zizmor.yml/badge.svg)](https://github.com/acgetchell/markov-chain-monte-carlo/actions/workflows/zizmor.yml)

![Ising energy trace](https://raw.githubusercontent.com/acgetchell/markov-chain-monte-carlo/baef8747db4d9afa4f77dd3229f9548fdd7faa30/docs/assets/ising_energy_trace.png)

_This historical illustration shows one open-boundary 1-D Ising chain with 50 spins, β = 0.5, J = 1, seed 42, 5,000 burn-in steps, and 20,000 recorded steps.
The current example runs four chains. `just notebook-check` regenerates `target/ising_1d_trace.csv`, the executed notebook, and the four-chain PNG under
`target/notebooks/`. Running `just notebook-ising-figure` updates the local `docs/assets/ising_energy_trace.png`. The image above stays pinned to its original
commit._

Research-oriented Metropolis-Hastings tools in Rust for ordinary numeric states, large combinatorial state spaces, and proposal implementations that need
rollback-safe mutation or delayed commits.

## Contents

- [Introduction](#-introduction)
- [Use this crate when](#-use-this-crate-when)
- [Quick start](#-quick-start)
- [API at a glance](#-api-at-a-glance)
- [Features](#-features)
- [Cargo features](#-cargo-features)
- [Scientific basis](#-scientific-basis)
- [Validation model](#-validation-model)
- [Documentation map](#-documentation-map)
- [Examples](#-examples)
- [Benchmarking](#-benchmarking)
- [Ecosystem](#-ecosystem)
- [Limitations and roadmap](#-limitations-and-roadmap)
- [Contributing](#-contributing)
- [Citation](#-citation)
- [References](#-references)
- [AI Agents](#-ai-agents)
- [License](#-license)

## 📐 Introduction

This library implements composable Metropolis-Hastings sampling in Rust for application-specific state spaces, proposals, and observables. Domain code
owns the model and proposal kernel; the sampler owns transition bookkeeping, acceptance decisions, and measurement workflows.

Targets return unnormalized natural log weights. Proposals describe the same concrete transition they generate, with proposal asymmetry in the Hastings
correction. Numeric examples, spin systems, and triangulation moves use this same contract.

🚧 **Pre-release (0.x)** — This is research software under active development. APIs may change before 1.0.
API links point to the latest published documentation. Run `just doc` for the API reference matching this checkout.

## ✅ Use this crate when

- Application-specific states and proposals need reusable Metropolis-Hastings transition mechanics.
- Composable log weights represent model, bias, energy/action, or externally supplied regularizer terms.
- Large states benefit from in-place rollback or delayed commits.
- Long runs need streaming statistics, numeric traces, thinning, or validated checkpoints.
- Proposal development needs explicit Hastings ratios and empirical transition checks.

Proposal correctness, irreducibility, aperiodicity, equilibration, and scientific interpretation remain application responsibilities.

## 🚀 Quick start

Add the library and `rand` 0.10 to your crate:

```bash
cargo add markov-chain-monte-carlo
cargo add rand@0.10
```

The example imports `StdRng` and its traits from `rand`, so your application needs
to declare `rand` directly. You create and seed the generator, then pass it to the
sampler to control its randomness.

Enable checkpoint serialization when needed:

```bash
cargo add markov-chain-monte-carlo --features serde
```

Rust 1.101.0 or newer is required.

Minimal by-value Metropolis-Hastings sampler. This example demonstrates the transition mechanics; convergence assessment remains a separate analysis step.

```rust
use markov_chain_monte_carlo::prelude::by_value::*;
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};

#[derive(Clone)]
struct Scalar(f64);

struct Normal;
impl Target<Scalar> for Normal {
    fn log_prob(&self, state: &Scalar) -> f64 {
        -0.5 * state.0 * state.0
    }
}

struct RandomWalk {
    width: f64,
}
impl Proposal<Scalar> for RandomWalk {
    fn propose<R: Rng + ?Sized>(&self, current: &Scalar, rng: &mut R) -> Scalar {
        let delta = rng.random_range(-self.width..self.width);
        Scalar(current.0 + delta)
    }
}

fn main() -> Result<(), McmcError> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut chain = Chain::new(Scalar(0.0), &Normal)?;
    let proposal = RandomWalk { width: 1.0 };

    for _ in 0..1000 {
        let _ = chain.step(&Normal, &proposal, &mut rng)?;
    }

    assert!(chain.acceptance_rate() > 0.0);
    Ok(())
}
```

To run the repository's examples, follow the [environment setup guidance](#-contributing), then run these commands from the checkout:

```bash
just example ising_1d  # Run the one-dimensional Ising example
just examples         # Run all examples
just                  # List all public recipes, arguments, and descriptions
```

<a id="-choosing-an-api"></a>

## 🧭 API at a glance

| Need | Start here |
| --- | --- |
| Small states returned by value | [`Proposal`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/trait.Proposal.html) and `Chain::step` |
| Expensive state copies, with reliable rollback | [`ProposalMut`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/trait.ProposalMut.html) and `Chain::step_mut` |
| Score a concrete move before mutation | [`DelayedProposal`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/trait.DelayedProposal.html) and `Chain::step_delayed` |
| Keep plan metadata if a delayed transition fails | `step_delayed_with_error_info` on `Chain` or `Sampler` |
| Model and bias log weights | [`AdditiveTarget`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/struct.AdditiveTarget.html) |
| Repeated runs, chunks, thinning, or observation | [`Sampler`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/struct.Sampler.html) |
| Resume against a checked target | [`ChainCheckpoint`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/struct.ChainCheckpoint.html) |
| Retained numeric observations and CSV | [`TraceRecorder`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/struct.TraceRecorder.html) |
| Statistics without retaining every draw | [`OnlineStats`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/struct.OnlineStats.html) and [`BinningAnalysis`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/struct.BinningAnalysis.html) |
| Scalar proposal tuning during warmup | `AdaptiveScale`, `TunableProposal`, and `Sampler::warm_up*` |
| Scalar correlation, precision, or R-hat | `Autocorrelation`, `EssEstimate` (multi-chain mean/bulk/quantile), `TailEss`, `MeanMcse`, `QuantileMcse`, and `CombinedRhat`; see [analyzing chains][analyzing-chains] |
| Report R-hat, ESS, and MCSE together | `MultiChainDiagnostics::new(&chains)` shares ranks and ESS estimates for one observable |
| Original-chain rank plots | `PooledRanks::from_chains` and borrowed per-chain rank slices; deterministic average ties, with all supplied draws retained |
| Independent proposal validation | [`verify_detailed_balance*`](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/fn.verify_detailed_balance.html), density, and bin checks |

Use explicit step calls when every transition needs metadata. Bulk in-place runs skip observational telemetry hooks; delayed chunk observation can retain
per-step telemetry and post-step state. See the [proposal testing workflow][validating-proposals] and the generated API contracts for each method.
The checkout's crate-level **API migration** section records signature, telemetry, thinning, and checkpoint changes since earlier APIs.

## ✨ Features

- Additive target composition keeps model/bias weights separate from proposal corrections.
- By-value, in-place rollback, and delayed-commit proposals share log-space acceptance with typed invalid-value errors.
- Checkpoints recompute cached log weights against the resumed target; optional `serde` support uses a canonical portable shape.
- Detailed-balance diagnostics compare representative discrete transition flows, continuous density ratios, and sampled proposal bins.
- Fixed two-dimensional reference distributions with analytical moments are available behind `benchmarks`.
- Repeated and resumable runs support iterator sampling, observation, counter resets after burn-in, and positive validated thinning intervals.
- Scalar adaptive warmup tunes a bounded proposal scale; production keeps the final scale fixed.
- Scalar autocorrelation, single-chain and multi-chain ESS, measured ESS/second, mean/quantile MCSE, and R-hat have typed unavailable results.
  Multi-chain ESS accounts for between-chain disagreement; MCSE reports uncertainty in estimated summaries in original observable units.
- Streaming statistics and binning summaries avoid retaining every sample.
- Pooled rank data preserve original chain and draw order for downstream plots without a rendering dependency.
- Trace recording retains chain IDs, acceptance metadata, and target log weights for CSV export.

## 📦 Cargo features

No Cargo features are enabled by default. Scalar diagnostics need no optional feature.

| Feature | Capability |
| --- | --- |
| `benchmarks` | Fixed Rosenbrock, Neal's funnel, Gaussian mixture, and banana `BenchmarkTarget` presets |
| `serde` | Save chain and sampler checkpoints, restore `ChainCheckpoint` for validated resume, and round-trip `Step<I>` and `DiscreteProposalRatio` |
| `tracing` | DEBUG loop spans and TRACE events for completed transitions |

<a id="tracing-setup"></a>

For `tracing`, install an application-owned subscriber before sampling. The checkout's crate-level **Tracing contract** includes setup, event fields,
timing costs, and counter semantics. Build it with `just doc`; the library never installs a subscriber.

## 🧪 Scientific basis

The Metropolis-Hastings acceptance probability is

```text
alpha(x, y) = min(1, exp(log pi(y) - log pi(x) + log q(x | y) - log q(y | x)))
```

`Target<S>` supplies the unnormalized log weight; the proposal supplies the reverse/forward log ratio for that same move. Additive target terms change
the sampled distribution, while proposal corrections account for how moves are generated. See [scientific basis and scope][scientific-basis] for
assumptions, arithmetic conventions, method definitions, and diagnostic limitations, and the [method-to-source index][method-sources] for attribution.

## ✅ Validation model

The crate checks local transition mechanics: invalid floating-point values, acceptance, counters, cached weights, checkpoint restoration, and proposal
rollback/commit contracts. Deterministic and property tests exercise these contracts; representative empirical checks help proposal authors detect errors.

Independent fixtures cross-check rank-normalized R-hat, multi-chain ESS, and MCSE against pinned ArviZ results, and pooled ranks against SciPy.
The [analysis guide][analyzing-chains] documents versions, numerical conventions, and commands to verify exported Rust results. The plotting notebook
renders those results; ArviZ and SciPy are isolated validation dependencies, not Rust library dependencies.

These checks do not establish irreducibility, aperiodicity, equilibration, or convergence. Correlated uncertainty and observable-specific diagnostics need
scientific assessment. The [reviewer guide][reviewer-guide] maps claims to evidence and reproducible checks.

<a id="-documentation"></a>

## 🗺️ Documentation map

| Question | Owner |
| --- | --- |
| Which API and caller contract? | [Published API reference](https://docs.rs/markov-chain-monte-carlo/latest/markov_chain_monte_carlo/); `just doc` for this checkout |
| Which assumptions, methods, and limitations? | [Scientific basis][scientific-basis] |
| Which literature supports each method? | [References and source index][method-sources] |
| How do I validate a proposal? | [Validating proposals][validating-proposals] |
| How do I analyze traces and unavailable estimates? | [Analyzing chains][analyzing-chains] |
| How are benchmark targets defined? | [Reference distributions][benchmark-distributions] |
| How do I assess the crate's evidence? | [Reviewer guide][reviewer-guide] |
| Where does implementation or documentation belong? | [Code organization][code-organization] |
| How do I develop, benchmark, or release? | [Developing][developing], [benchmarking][benchmarking], and [releasing][releasing] |
| What changed or remains planned? | [Changelog](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/CHANGELOG.md) and [roadmap][roadmap] |
| How do I report a vulnerability? | [Security policy](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/SECURITY.md) |

Repository guides and source examples follow `main`; API links use docs.rs `latest`. Run `just doc` for the API reference matching this checkout.

## 🧪 Examples

Example workflows live in [`examples/`](https://github.com/acgetchell/markov-chain-monte-carlo/tree/main/examples):

| Example | Workflow |
| --- | --- |
| `adaptive_normal` | Tune a bounded proposal scale during warmup, then freeze it for production |
| `additive_target_bias` | Compose model and bias log weights |
| `benchmark_distributions` | Compare seeded sampling against reference distributions with analytical moments |
| `delayed_chunked_telemetry` | Resume chunks while recording delayed-step telemetry |
| `detailed_balance` | Check by-value, in-place, delayed, and batch transition flows |
| `ising_1d` | Compare baseline and cold spin chains using energy/magnetization traces, ranks, ACF, ESS, MCSE, R-hat, and prefix efficiency |
| `iterator_sampling` | Drive a sampler as an iterator |
| `normal_1d` | Sample a normal target with a by-value random walk |

Run `just examples` for all validated examples or `just example NAME` for one. The reference-distribution example requires `--features benchmarks`
when run directly with Cargo.

Run `just diagnostic-plots` for original-chain rank overlays, bulk/tail ESS and relative-ESS curves, traces, ACF, and saved numeric reports.
The Ising example compares two temperatures using four chains per temperature, with 5,000 warmup steps and 20,000 production draws per chain.
`just notebook-check` executes both this workflow and the Ising trace-analysis notebook under `target/notebooks/`.
See [analyzing chains][analyzing-chains] for input selection, timing scope, exports, and error handling; these demonstrations do not certify convergence.
This crate is a library: the examples and notebook are contributor workflows, with no installed CLI.

<a id="performance"></a>

## 📈 Benchmarking

[Benchmarking][benchmarking] owns workload contracts, reproduction commands, and the shared `research-repo-tools` publication workflow.
Use `just bench-save-baseline NAME` to save this checkout's local stepping measurements, then compare later runs with `just bench-compare NAME`.

<!-- PERFORMANCE:BEGIN -->

![Selected timing point ratios](https://raw.githubusercontent.com/acgetchell/markov-chain-monte-carlo/v0.5.3/docs/assets/release-performance.svg)

Complete run: `8b1c72b02458bd215d6eff0f58dfb8720bcd807ac7238e440e9146e3e6c104fa`.

Trial 1 of this complete run (separate trial; no pooled significance claim).

Selected trial run (CSV/plot identity): `495f250bf7e3cefba3d2c52710781f8f5a2b0b5e0c5529defe1f9a2f484376ab`. Statistic: median. Unit: ns. Confidence level: 95%.

- Baseline v0.5.2: baseline phase, v0.5.2, revision 389039f123e989afd20484969eca650017c08d92.
- Current v0.5.3: current phase, v0.5.3 working-tree snapshot based on commit 3fcdcbb739b839531bf28a2cf247aaa69f3dff2e; measured source SHA-256
  cea2e6f5be27fd7fab41fb373161ca3f441b7dc90137106e16fadb25e01c9f9a.

| Case | Baseline v0.5.2 | Current v0.5.3 | Baseline / current |
| --- | --- | --- | --- |
| By-value step | 16.9114<br>[16.9032, 16.9261] | 17.6295<br>[17.6111, 17.6529] | 0.959268 |
| In-place accepted step | 13.9542<br>[13.9152, 14.0083] | 14.2919<br>[14.2717, 14.3093] | 0.976374 |
| In-place rollback step | 200.219<br>[199.861, 200.84] | 198.274<br>[197.765, 198.668] | 1.00981 |
| Delayed accepted step | 10.4209<br>[10.4091, 10.4377] | 10.9795<br>[10.9573, 10.9919] | 0.949128 |
| Delayed rejected step | 10.6111<br>[10.5948, 10.6318] | 11.0204<br>[11.0024, 11.0313] | 0.96286 |
| Delayed no-plan step | 0.725762<br>[0.725236, 0.726314] | 0.72456<br>[0.723814, 0.725005] | 1.00166 |
| By-value sampling (100 steps) | 1683.97<br>[1680.65, 1687.83] | 1727.66<br>[1725.61, 1731.31] | 0.974714 |
| In-place sampling (100 steps) | 1294.53<br>[1293.71, 1294.91] | 1347.89<br>[1346.64, 1349.66] | 0.960413 |
| Delayed sampling (100 steps) | 864.058<br>[863.535, 864.697] | 927.872<br>[925.499, 928.739] | 0.931225 |
| Buffered observation (100 steps) | 1717.69<br>[1715.63, 1720.7] | 1756.6<br>[1754.87, 1757.87] | 0.977853 |
| Manual online sum (100 steps) | 1278.22<br>[1277.18, 1279.52] | 1362.3<br>[1358.06, 1366.43] | 0.938286 |
| Online statistics (100 steps) | 1464.68<br>[1462.27, 1467.46] | 1761.65<br>[1758.73, 1765.77] | 0.831425 |
| Binning analysis (100 steps) | 2311.01<br>[2307.8, 2314.7] | 2874.65<br>[2866.72, 2881.43] | 0.803929 |

Intervals are recorded marginal timing intervals; ratios are point estimates, with no ratio intervals or significance claims.
Ratio is numerator time / denominator time; greater than one means less denominator time.

- Baseline / current: ratio; numerator = Baseline v0.5.2; denominator = Current v0.5.3.

Selection coverage:

- Baseline v0.5.2: 13 selected; 0 unavailable rows; 9 phase cases omitted. Complete evidence is retained independently.
- Current v0.5.3: 13 selected; 0 unavailable rows; 9 phase cases omitted. Complete evidence is retained independently.
- [Complete run evidence][rrt-performance-link-1]
- [Evidence envelope][rrt-performance-link-2]
- [Selected timings CSV](https://github.com/acgetchell/markov-chain-monte-carlo/blob/v0.5.3/docs/assets/release-performance.csv)

<!-- rumdl-disable MD041 -->

These fixed-seed stepping workloads describe transition and observation overhead.
They do not establish convergence, mixing, effective sample size, or scientific efficiency.

The campaign acquires two paired trials on one host, baseline first in trial 1
and current first in trial 2. The README shows trial 1 by prior declaration.
The complete report retains both trials, original raw samples, realized phase
order, and collection timestamps. Temperature, clock frequency, power state
and background load can still drift within or between pairs.

Ratios are baseline median time divided by current median time. A value above one
means a lower observed current median. Criterion's intervals describe variation
within a phase. Comparing the paired results can reveal sensitivity to phase
order, but two paired trials provide limited evidence about between-trial
variation and causal release effects.

[rrt-performance-link-1]:
  <https://github.com/acgetchell/markov-chain-monte-carlo/blob/v0.5.3/docs/performance/runs/runs/8b1c72b02458bd215d6eff0f58dfb8720bcd807ac7238e440e9146e3e6c104fa/run.json>

[rrt-performance-link-2]:
  <https://github.com/acgetchell/markov-chain-monte-carlo/blob/v0.5.3/docs/performance/runs/runs/8b1c72b02458bd215d6eff0f58dfb8720bcd807ac7238e440e9146e3e6c104fa/evidence.json>

<!-- PERFORMANCE:END -->

## 🧩 Ecosystem

This crate is part of a broader Rust ecosystem for computational geometry and simulation:

- [`causal-triangulations`](https://crates.io/crates/causal-triangulations) — CDT physics and simulation
- [`delaunay`](https://crates.io/crates/delaunay) — geometric primitives and triangulations
- [`la-stack`](https://crates.io/crates/la-stack) — fixed-size linear algebra

The long-term architecture separates:

- **Geometry**: triangulations and geometric predicates
- **Sampling**: this crate
- **Physics**: CDT actions, observables, and domain-specific dynamics

<a id="-reviewer-guide"></a>

## 🛣️ Limitations and roadmap

The crate supplies sampling mechanics and empirical diagnostics. Domain code owns model choice, valid proposals, reproducible random streams,
equilibration, and precision thresholds. Classical split R-hat is not rank-normalized or folded; ESS and MCSE are observable-specific.
Mean MCSE requires finite population moments; finite heavy-tail output does not establish their existence. Tied quantiles can leave MCSE unavailable.

Sequential multi-chain workflows and cross-chain diagnostics are available today. Built-in parallel-chain orchestration, tempering, and dedicated
learned-proposal integrations remain roadmap work. Externally supplied learned log weights can already be composed as target terms; training energy models
or proposal policies remains outside this crate's scope. See the [roadmap][roadmap] and [reviewer guide][reviewer-guide].

## 🤝 Contributing

See [CONTRIBUTING.md](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/CONTRIBUTING.md) for the full contributor guide (project layout,
development workflow, code style, testing, documentation layout, performance/benchmarking, and the release process). Community expectations live in
[`CODE_OF_CONDUCT.md`](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/CODE_OF_CONDUCT.md). AI assistants should follow
[`AGENTS.md`](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/AGENTS.md).

## 📚 Citation

If you use this software in academic work or downstream research software, cite the Zenodo DOI and
include the software metadata from [CITATION.cff][citation-metadata].

- DOI: <https://doi.org/10.5281/zenodo.20033111>
- Citation metadata: [CITATION.cff][citation-metadata]

```bibtex
@software{getchell_markov_chain_monte_carlo,
  author = {Adam Getchell},
  title = {markov-chain-monte-carlo: A composable MCMC framework for Rust},
  doi = {10.5281/zenodo.20033111},
  url = {https://github.com/acgetchell/markov-chain-monte-carlo}
}
```

For release-specific fields such as version, release date, and ORCID, prefer [CITATION.cff][citation-metadata].

[citation-metadata]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/CITATION.cff

## 🔎 References

For canonical background references for Metropolis-Hastings, MCMC, and the example models, see
[bibliographic records and method-to-source index][method-sources].

## 🤖 AI Agents

AI coding assistants should read [`AGENTS.md`](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/AGENTS.md) before proposing or applying
changes. See [CONTRIBUTING.md](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/CONTRIBUTING.md#ai-assisted-development) for the repository's
AI-assisted development note.

## 📜 License

This project is licensed under the [BSD 3-Clause License](https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/LICENSE).

[analyzing-chains]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/ANALYZING_CHAINS.md
[benchmark-distributions]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/benchmark_distributions.md
[benchmarking]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/BENCHMARKING.md
[code-organization]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/code_organization.md
[developing]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/dev/DEVELOPING.md
[method-sources]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/REFERENCES.md
[releasing]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/RELEASING.md
[reviewer-guide]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/reviewer_guide.md
[roadmap]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/roadmap.md
[scientific-basis]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/scientific_basis.md
[validating-proposals]: https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/docs/VALIDATING_PROPOSALS.md

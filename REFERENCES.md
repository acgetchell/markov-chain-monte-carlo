# References and citations

This page owns bibliographic records and method provenance. See the [README](README.md) for getting started and
[scientific basis and scope](docs/scientific_basis.md) for assumptions, mathematical contracts, and limitations.

## Contents

- [How to cite this library](#how-to-cite-this-library)
- [Method-to-source index](#method-to-source-index)
- [Background references](#background-references)
- [Related crates](#related-crates)
- [AI-assisted development tools](#ai-assisted-development-tools)

## How to cite this library

If you use this library in your research or project, please cite the Zenodo DOI and the structured metadata in [CITATION.cff](CITATION.cff). This file can be
processed by GitHub and other citation platforms.

- DOI: <https://doi.org/10.5281/zenodo.20033111>
- Citation metadata: [CITATION.cff](CITATION.cff)

## Method-to-source index

Sources for implemented methods are distinguished from general background and comparisons with methods outside this crate's scope.
Independent methods are alphabetical within each group; the bibliography retains its existing citation numbers.

| Group | Method or topic | Sources and role |
| --- | --- | --- |
| Sampling | [Adaptive warmup](docs/scientific_basis.md#adaptive-warmup) | [25](#ref-25) for stochastic approximation and [12](#ref-12) for MCMC scale adaptation. This crate chooses the bounded indicator update |
| Sampling | [Additive target terms](docs/scientific_basis.md#additive-target-terms) | [1](#ref-1), [2](#ref-2), the Metropolis-Hastings contract applied to a combined log weight |
| Sampling | [Metropolis-Hastings acceptance](docs/scientific_basis.md#metropolis-hastings-contract) | [1](#ref-1), [2](#ref-2), original algorithm sources |
| Statistics and diagnostics | [Autocorrelation and integrated time](docs/scientific_basis.md#autocorrelation-estimator-contract) | [8](#ref-8), initial sequence estimators; [15](#ref-15), trace-length caution only |
| Statistics and diagnostics | [Binning](docs/scientific_basis.md#binning-analysis) | [7](#ref-7), blocking for correlated uncertainty |
| Statistics and diagnostics | [Classical split R-hat](docs/scientific_basis.md#classical-split-r-hat) | [22](#ref-22), original multiple-sequence diagnostic; [13](#ref-13), implemented split variance ratio; [14](#ref-14), rank/folded improvements |
| Statistics and diagnostics | [ESS and efficiency](docs/scientific_basis.md#ess-and-wall-clock-efficiency) | [8](#ref-8), [13](#ref-13), integrated-time relation; Stan's pooled multi-chain ESS is a different estimator |
| Statistics and diagnostics | [Folded and combined R-hat](docs/scientific_basis.md#folded-and-combined-r-hat) | [14](#ref-14), Section 4.2, equation (15); [20](#ref-20), independent component and maximum fixtures |
| Statistics and diagnostics | [Monte Carlo standard errors](docs/scientific_basis.md#monte-carlo-standard-errors) | [14](#ref-14), Section 4.4, beta/order-statistic quantile uncertainty; [19](#ref-19), pinned mean and quantile MCSE conventions. The [Ising energy mean](notebooks/ising_trace_analysis.ipynb) uses [8](#ref-8) for single-chain integrated time. See [30](#ref-30), Section 3.1, for MCSE background using batch means. |
| Statistics and diagnostics | [Multi-chain ESS](docs/scientific_basis.md#multi-chain-effective-sample-size) | [8](#ref-8), initial sequence; [14](#ref-14), Sections 3.2, 4.1, 4.3, bulk/tail/quantile methods; [19](#ref-19), pinned lag boundary and regularization |
| Statistics and diagnostics | [Online statistics](docs/scientific_basis.md#online-statistics) | [6](#ref-6), Welford accumulation |
| Statistics and diagnostics | [Proposal validation](docs/scientific_basis.md#proposal-validation) | [1](#ref-1), [2](#ref-2), transition-flow identity; [11](#ref-11), simultaneous bin tolerance for independent draws |
| Statistics and diagnostics | [Quantile point estimates](docs/scientific_basis.md#monte-carlo-standard-errors) | [26](#ref-26), type-7 interpolation of the original draws |
| Statistics and diagnostics | [Rank-normalized split R-hat](docs/scientific_basis.md#rank-normalized-split-r-hat) | [14](#ref-14), Sections 3.1 and 4.1, equation (14); [18](#ref-18), normal quantiles; [19](#ref-19), independent component fixtures |
| Statistics and diagnostics | [Rank plots and prefix efficiency](docs/ANALYZING_CHAINS.md#original-chain-ranks-and-prefix-efficiency) | [14](#ref-14), Section 4.5, visualization motivation; [19](#ref-19), pinned SciPy ranks and ArviZ prefix references |
| Numerical arithmetic | [Compensated summation](docs/scientific_basis.md#autocorrelation-estimator-contract) | [16](#ref-16), Kahan accumulation used by scalar diagnostics |
| Numerical arithmetic | [FastTwoSum](docs/scientific_basis.md#shared-conventions) | [27](#ref-27), recovery of addition roundoff after ordering by magnitude |
| Example models | [Banana](docs/benchmark_distributions.md#definitions-and-ground-truth) | [28](#ref-28), twisted Gaussian with the second coordinate reflected |
| Example models | [Ising chain](docs/ANALYZING_CHAINS.md#follow-along-with-ising-observables) | [29](#ref-29), one-dimensional spin model |
| Example models | Neal's funnel | [17](#ref-17), original model; [10](#ref-10), conditional scale convention |
| Example models | Rosenbrock target | [9](#ref-9), normalized conditional-normal construction |
| General background | [Augmented-space proposal corrections](docs/VALIDATING_PROPOSALS.md#check-the-density-ratio) | [21](#ref-21), auxiliary-variable mappings and Jacobians; callers derive their proposal's correction |
| General background | MCMC and statistical physics | [3](#ref-3), [4](#ref-4), [5](#ref-5), textbooks and surveys |
| General background | [MCMC diagnostic interpretation](docs/ANALYZING_CHAINS.md#choose-the-quantity) | [24](#ref-24), practical numerical and visual analysis with ArviZ; [23](#ref-23), software credit |

## Background references

Reference numbers are stable citation identifiers. Each entry has a permanent anchor such as `#ref-6`; append new entries without renumbering existing ones.

1. <a name="ref-1"></a> Metropolis, Nicholas, Arianna W. Rosenbluth, Marshall N. Rosenbluth, Augusta H. Teller, and Edward Teller. "Equation of State
   Calculations by Fast Computing Machines." *The Journal of Chemical Physics* 21, no. 6 (1953): 1087-1092. DOI:
   [10.1063/1.1699114](https://doi.org/10.1063/1.1699114)
2. <a name="ref-2"></a> Hastings, W. K. "Monte Carlo Sampling Methods Using Markov Chains and Their Applications." *Biometrika* 57, no. 1 (1970): 97-109. DOI:
   [10.1093/biomet/57.1.97](https://doi.org/10.1093/biomet/57.1.97)
3. <a name="ref-3"></a> Brooks, Steve, Andrew Gelman, Galin Jones, and Xiao-Li Meng, eds. *Handbook of Markov Chain Monte Carlo*. Boca Raton: CRC Press, 2011.
   DOI: [10.1201/b10905](https://doi.org/10.1201/b10905)
4. <a name="ref-4"></a> Robert, Christian P., and George Casella. *Monte Carlo Statistical Methods*. 2nd ed. New York: Springer, 2004. DOI:
   [10.1007/978-1-4757-4145-2](https://doi.org/10.1007/978-1-4757-4145-2)
5. <a name="ref-5"></a> Landau, David P., and Kurt Binder. *A Guide to Monte Carlo Simulations in Statistical Physics*. 4th ed. Cambridge: Cambridge University
   Press, 2014. DOI: [10.1017/CBO9781139696463](https://doi.org/10.1017/CBO9781139696463)
6. <a name="ref-6"></a> Welford, B. P. "Note on a Method for Calculating Corrected Sums of Squares and Products." *Technometrics* 4, no. 3 (1962): 419-420. DOI:
   [10.1080/00401706.1962.10490022](https://doi.org/10.1080/00401706.1962.10490022)
7. <a name="ref-7"></a> Flyvbjerg, H., and H. G. Petersen. "Error Estimates on Averages of Correlated Data." *The Journal of Chemical Physics* 91, no. 1 (1989):
   461-466. DOI: [10.1063/1.457480](https://doi.org/10.1063/1.457480)
8. <a name="ref-8"></a> Geyer, Charles J. "Practical Markov Chain Monte Carlo." *Statistical Science* 7, no. 4 (1992): 473-483.
   DOI: [10.1214/ss/1177011137](https://doi.org/10.1214/ss/1177011137).
   [Author's initial sequence estimator documentation](https://www.stat.umn.edu/geyer/mcmc/library/mcmc/html/initseq.html).
9. <a name="ref-9"></a> Pagani, Filippo, Martin Wiegand, and Saralees Nadarajah. "An n-dimensional Rosenbrock Distribution for MCMC Testing." 2020.
   [arXiv:1903.09556](https://arxiv.org/abs/1903.09556). Section 4 supplies the conditional-normal construction and normalization of the two-dimensional family.
10. <a name="ref-10"></a> Stan Development Team. "Efficiency Tuning: Example: Neal's Funnel." *Stan User's Guide*.
    [Funnel definition and scale convention](https://mc-stan.org/docs/stan-users-guide/efficiency-tuning.html#example-neals-funnel).
11. <a name="ref-11"></a> Hoeffding, Wassily. "Probability Inequalities for Sums of Bounded Random Variables." *Journal of the American Statistical Association*
    58, no. 301 (1963): 13-30. DOI: [10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830). The bounded independent-sum inequality and
    a union bound supply the simultaneous tolerance used by `verify_proposal_bins`.
12. <a name="ref-12"></a> Andrieu, Christophe, and Johannes Thoms. "A Tutorial on Adaptive MCMC." *Statistics and Computing* 18 (2008): 343-373. DOI:
    [10.1007/s11222-008-9110-y](https://doi.org/10.1007/s11222-008-9110-y). Section 5.1.2 discusses acceptance-based global scale adaptation; this crate uses
    a bounded acceptance-indicator update during finite warmup without covariance learning.
13. <a name="ref-13"></a> Stan Development Team. *Stan Reference Manual*, version 2.29.
    [Section 16.3: Notation for samples, chains, and draws](https://mc-stan.org/docs/2_29/reference-manual/notation-for-samples-chains-and-draws.html)
    specifies classical split R-hat;
    [section 16.4: Effective sample size](https://mc-stan.org/docs/2_29/reference-manual/effective-sample-size.html)
    gives the integrated-time relationship and also describes Stan's distinct multi-chain estimator.
14. <a name="ref-14"></a> Vehtari, Aki, Andrew Gelman, Daniel Simpson, Bob Carpenter, and Paul-Christian Bürkner.
    "Rank-Normalization, Folding, and Localization: An Improved R̂ for Assessing Convergence of MCMC (with Discussion)."
    *Bayesian Analysis* 16, no. 2 (2021): 667-718.
    DOI: [10.1214/20-BA1221](https://doi.org/10.1214/20-BA1221). [arXiv:1903.08008v5](https://arxiv.org/abs/1903.08008v5).
    Sections 3.1 and 4.1, equation (14), define the implemented rank-normalized split component. Section 4.2, equation (15), defines folding and the
    combined maximum. Sections 1.2 and 5.1 and Appendix A motivate the diagnostic's heavy-tail and location sensitivity.
    Section 4.5 motivates pooled-rank plots and efficiency curves for increasing draw prefixes. The example's discrete pooled-bin reference preserves
    average-rank ties instead of imposing a continuous-uniform heuristic.
15. <a name="ref-15"></a> Foreman-Mackey, Dan, and contributors. "Autocorrelation Analysis & Convergence." *emcee documentation*.
    [Trace-length discussion](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/).
    Context for the example notebook's heuristic short-trace caution; the crate uses Geyer's estimator, not emcee's window selection.
16. <a name="ref-16"></a> Kahan, W. "Pracniques: Further Remarks on Reducing Truncation Errors." *Communications of the ACM* 8, no. 1 (1965): 40.
    DOI: [10.1145/363707.363723](https://doi.org/10.1145/363707.363723).
17. <a name="ref-17"></a> Neal, Radford M. "Slice Sampling." *The Annals of Statistics* 31, no. 3 (2003): 705-767.
    DOI: [10.1214/aos/1056562461](https://doi.org/10.1214/aos/1056562461). [arXiv:physics/0009028](https://arxiv.org/abs/physics/0009028).
    Section 8 introduces the funnel model; this crate adopts its two-dimensional marginal, not the slice-sampling algorithm.
18. <a name="ref-18"></a> Wichura, Michael J. "Algorithm AS 241: The Percentage Points of the Normal Distribution."
    *Applied Statistics* 37, no. 3 (1988): 477-484. DOI: [10.2307/2347330](https://doi.org/10.2307/2347330).
    Rational approximations used for rank-normalization scores. Coefficients are also available in
    [CPython 3.13.7's implementation](https://github.com/python/cpython/blob/v3.13.7/Modules/_statisticsmodule.c).
19. <a name="ref-19"></a> ArviZ developers. *ArviZ* 0.22.0,
    [diagnostics implementation](https://github.com/arviz-devs/arviz/blob/v0.22.0/arviz/stats/diagnostics.py).
    The software paper [23](#ref-23) credits the package authors; this versioned record identifies the implementation used for numerical comparisons.
    Independent `rhat(method="z_scale")` reference for the rank-normalized split component, using SciPy 1.16.2 and NumPy 2.2.6.
    `method="rank"` instead returns the combined rank/folded maximum and is not the component oracle.
    Also the independent oracle for multi-chain mean/bulk/tail/quantile ESS and mean/quantile MCSE in
    [retained fixtures](tests/fixtures/ess.json), reproduced by [the pinned generator](tests/fixtures/generate_ess.py).
    ArviZ's constant-data ESS sentinels and zero collapsed quantile MCSE are retained as reference evidence but deliberately unavailable in this crate.
    Its raw ESS span-below-`1e-15` sentinel is also deliberately omitted to preserve computable variation across changes of units.
    The [prefix generator](tests/fixtures/generate_diagnostic_plots.py) pairs these public estimators with SciPy 1.16.2's
    [`rankdata(method="average")`](https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.rankdata.html) for independently reranked
    [plot fixtures](tests/fixtures/diagnostic_plots.json). Plot ranks include all original prefix draws; estimator ranks follow their split convention.
20. <a name="ref-20"></a> Bürkner, Paul-Christian, Jonah Gabry, Matthew Kay, and Aki Vehtari. [*posterior*](https://mc-stan.org/posterior/authors.html) 1.7.0,
    [R-hat implementation](https://github.com/stan-dev/posterior/blob/v1.7.0/R/convergence.R).
    Independent `posterior::rhat` oracle for both rank-based components and their maximum, with R 4.5.1 and matrixStats 1.5.0.
    Folding uses all original draws for the pooled median before first/last-half splitting, including odd middle draws.
    The crate retains its stricter policy of rejecting any constant split half; posterior 1.7.0 can compute a value when only one half is constant.
    The [Python reproduction script](tests/fixtures/generate_combined_rhat.py) checks these retained values using [19](#ref-19)'s `z_scale` component
    on original and median-folded chains, preserving posterior's fold-before-split convention without an R runtime.
21. <a name="ref-21"></a> Green, Peter J. "Reversible Jump Markov Chain Monte Carlo Computation and Bayesian Model Determination."
    *Biometrika* 82, no. 4 (1995): 711-732. DOI: [10.1093/biomet/82.4.711](https://doi.org/10.1093/biomet/82.4.711).
    Section 3.3 supplies background for caller-owned augmented-space proposal corrections:
    auxiliary-variable mappings, dimension matching, and Jacobian factors.
22. <a name="ref-22"></a> Gelman, Andrew, and Donald B. Rubin. "Inference from Iterative Simulation Using Multiple Sequences."
    *Statistical Science* 7, no. 4 (1992): 457-472. DOI: [10.1214/ss/1177011136](https://doi.org/10.1214/ss/1177011136).
    Original multiple-sequence convergence diagnostic and dispersed-initialization motivation;
    the implemented split and rank/folded conventions follow [13](#ref-13) and [14](#ref-14).
23. <a name="ref-23"></a> Kumar, Ravin, Colin Carroll, Ari Hartikainen, and Osvaldo Martin.
    "ArviZ a Unified Library for Exploratory Analysis of Bayesian Models in Python." *Journal of Open Source Software* 4, no. 33 (2019): 1143.
    DOI: [10.21105/joss.01143](https://doi.org/10.21105/joss.01143). Software credit for the ArviZ package used in [19](#ref-19)'s pinned reference checks.
24. <a name="ref-24"></a> Osvaldo A. Martin, Oriol Abril-Pla, and Jordan Deklerk. *Exploratory Analysis of Bayesian Models*.
    Zenodo, 2025; online edition updated 2026.
    DOI: [10.5281/zenodo.15127548](https://doi.org/10.5281/zenodo.15127548). [Online book](https://arviz-devs.github.io/EABM/).
    [Chapter 4: MCMC Diagnostics](https://arviz-devs.github.io/EABM/Chapters/MCMC_diagnostics.html)
    provides practical guidance on traces, ranks, R-hat, ESS, and MCSE.
    The authors recommend this concept DOI, which resolves to the latest version;
    estimator papers and pinned implementation records specify the crate's numerical methods.
25. <a name="ref-25"></a> Robbins, Herbert, and Sutton Monro. "A Stochastic Approximation Method."
    *The Annals of Mathematical Statistics* **22** (1951), 400–407.
    DOI: [10.1214/aoms/1177729586](https://doi.org/10.1214/aoms/1177729586).
26. <a name="ref-26"></a> Hyndman, Rob J., and Yanan Fan. "Sample Quantiles in Statistical Packages."
    *The American Statistician* **50** (1996), 361–365.
    DOI: [10.1080/00031305.1996.10473566](https://doi.org/10.1080/00031305.1996.10473566).
27. <a name="ref-27"></a> Dekker, T. J. "A floating-point technique for extending the available precision."
    *Numerische Mathematik* **18** (1971), 224–242.
    DOI: [10.1007/BF01397083](https://doi.org/10.1007/BF01397083).
28. <a name="ref-28"></a> Haario, Heikki, Eero Saksman, and Johanna Tamminen. "Adaptive proposal distribution for random walk Metropolis algorithm."
    *Computational Statistics* **14** (1999), 375–395.
    DOI: [10.1007/s001800050022](https://doi.org/10.1007/s001800050022).
29. <a name="ref-29"></a> Ising, Ernst. "Beitrag zur Theorie des Ferromagnetismus."
    *Zeitschrift für Physik* **31** (1925), 253–258.
    DOI: [10.1007/BF02980577](https://doi.org/10.1007/BF02980577).
30. <a name="ref-30"></a> Flegal, James M., Murali Haran, and Galin L. Jones. "Markov Chain Monte Carlo: Can We Trust the Third Significant Figure?"
    *Statistical Science* **23**, no. 2 (2008), 250–260.
    DOI: [10.1214/08-STS257](https://doi.org/10.1214/08-STS257).

## Related crates

This crate is part of a small Rust ecosystem for geometry, linear algebra, sampling, and simulation:

- [`causal-triangulations`](https://crates.io/crates/causal-triangulations)
- [`delaunay`](https://crates.io/crates/delaunay)
- [`la-stack`](https://crates.io/crates/la-stack)

## AI-assisted development tools

- Anthropic. "Claude." <https://www.anthropic.com/claude>.
- CodeRabbit AI, Inc. "CodeRabbit." <https://coderabbit.ai/>.
- OpenAI. "ChatGPT." <https://openai.com/chatgpt>.
- OpenAI. "Codex." <https://openai.com/codex>.

All AI-generated output was reviewed and/or edited by the maintainer. No generated content was used without human oversight.

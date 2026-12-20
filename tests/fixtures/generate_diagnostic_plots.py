# /// script
# requires-python = "==3.13.7"
# dependencies = ["arviz==0.22.0", "numpy==2.2.6", "scipy==1.16.2"]
# ///
"""Verify plot ranks and reranked prefix diagnostics with isolated pinned oracles.

``uv run --script tests/fixtures/generate_diagnostic_plots.py`` verifies retained
evidence; ``--emit`` prints new evidence for deliberate retention. ``--report PATH``
cross-checks an exported Rust report, including every prefix's actual inputs.
"""

import hashlib
import json
import math
import platform
import runpy
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, assert_never

import numpy as np

FIXTURES = Path(__file__).resolve().parent
ESS = runpy.run_path(str(FIXTURES / "generate_ess.py"))
CASE_NAMES = ("independent", "positive_correlation", "location_disagreement", "scale_disagreement", "counts")
PREFIXES = (7, 16, 31)
VERSIONS = {
    "python": "3.13.7",
    "arviz": "0.22.0",
    "numpy": "2.2.6",
    "scipy": "1.16.2",
}


@dataclass(frozen=True, slots=True)
class _Estimated:
    """Finite scalar accepted by parse_estimate, without an unavailable reason."""

    value: float


@dataclass(frozen=True, slots=True)
class _Unavailable:
    """Explicit absence accepted by parse_estimate, with a diagnostic reason."""

    reason: str


def parse_estimate(raw: object, context: str) -> _Estimated | _Unavailable:
    """Parse a scalar alternative instead of trusting status plus optional fields."""
    if not isinstance(raw, dict) or "value" not in raw:
        message = f"{context}: invalid plot report structure: scalar requires status and value"
        raise ValueError(message)
    value = raw["value"]
    reason = raw.get("reason")
    if raw.get("status") == "estimated":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or reason is not None:
            message = f"{context}: estimated scalar requires a finite number and no unavailable reason"
            raise ValueError(message)
        try:
            number = float(value)
        except OverflowError as error:
            message = f"{context}: estimated scalar is outside the finite range"
            raise ValueError(message) from error
        if math.isfinite(number):
            return _Estimated(number)
    elif raw.get("status") == "unavailable" and value is None and isinstance(reason, str) and reason.strip():
        return _Unavailable(reason)
    message = f"{context}: expected estimated status with finite value or unavailable status with null value and reason"
    raise ValueError(message)


def reference(chains: list[list[float]]) -> dict[str, Any]:
    """Compute SciPy ranks, ArviZ estimates and the order statistics bounding each available quantile MCSE."""
    from scipy.stats import beta, rankdata  # ty: ignore[import-not-found]  # noqa: PLC0415 - isolated pinned oracle.

    draws = np.asarray(chains, dtype=np.float64)
    estimates = ESS["references"](chains)
    unavailable = ESS["unavailable"](chains, estimates)
    ordered = np.sort(draws, axis=None)
    intervals = {}
    for label, probability in ESS["QUANTILES"]:
        if f"{label}_mcse" in unavailable:
            continue
        ess = estimates[f"{label}_ess"]
        # ArviZ _mcse_quantile uses these beta quantiles and outward-rounded order statistics.
        low, high = beta.ppf([0.1586553, 0.8413447], 1 + ess * probability, 1 + ess * (1 - probability))
        first = math.floor(max(low * ordered.size - 1, 0))
        last = math.ceil(min(high * ordered.size - 1, ordered.size - 1))
        intervals[label] = [float(ordered[first]), float(ordered[last])]
    return {
        "ranks": rankdata(draws, method="average").reshape(draws.shape).tolist(),
        "estimates": estimates,
        "unavailable": unavailable,
        "intervals": intervals,
    }


class EssInputError(ValueError):
    """The retained ESS source could not supply plot inputs."""


class EssDrawTypeError(TypeError):
    """An ESS draw or reference has an invalid type."""


def fixture() -> dict[str, Any]:
    """Reuse retained exact inputs; independently rerank and recompute each prefix."""
    source_path = FIXTURES / "ess.json"
    source_bytes = source_path.read_bytes()
    try:
        source = ESS["parse_fixture"](json.loads(source_bytes))
    except TypeError as error:
        message = f"{source_path}: {error}"
        raise EssDrawTypeError(message) from error
    except ValueError as error:
        message = f"{source_path}: {error}"
        raise EssInputError(message) from error
    selected = tuple((name, next(case.chains for case in source if case.name == name)) for name in CASE_NAMES)
    minimum_draws = max(PREFIXES)
    for name, chains in selected:
        if any(len(chain) < minimum_draws for chain in chains):
            message = f"{source_path}: {name}: plot prefixes require at least {minimum_draws} draws per chain"
            raise EssInputError(message)
    cases = []
    for name, original in selected:
        cases.append(
            {
                "name": name,
                "prefixes": [{"draws_per_chain": length, **reference([list(chain[:length]) for chain in original])} for length in PREFIXES],
            }
        )
    provenance = {
        **VERSIONS,
        "rank_source": "https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.rankdata.html",
        "ess_source": "https://github.com/arviz-devs/arviz/blob/v0.22.0/arviz/stats/diagnostics.py",
        "source_fixture": source_path.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "rank_method": "average_all_original_prefix_draws",
        "relative_tolerance": 2e-11,
        "absolute_tolerance": 2e-13,
        "command": "uv run --script tests/fixtures/generate_diagnostic_plots.py --emit",
    }
    return {"reference": provenance, "cases": cases}


def check_number(actual: object, expected: float | None, label: str) -> None:
    """Fail on availability changes as well as numeric drift."""
    if actual is None and expected is None:
        return
    if (
        actual is None
        or expected is None
        or isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not -sys.float_info.max <= actual <= sys.float_info.max
        or not math.isclose(actual, expected, rel_tol=2e-11, abs_tol=2e-13)
    ):
        message = f"{label}: actual={actual}, expected={expected}"
        raise ValueError(message)


def matches_numeric_row(observed: object, expected: list[float]) -> bool:
    """Match exact oracle numbers in order and reject JSON booleans that compare equal to numbers."""
    return isinstance(observed, list) and all(type(value) in (int, float) for value in observed) and observed == expected


def matches_ranks(observed: object, expected: list[list[float]]) -> bool:
    """Match one numeric row per original chain, including tied ranks."""
    return (
        isinstance(observed, list)
        and len(observed) == len(expected)
        and all(matches_numeric_row(row, ranks) for row, ranks in zip(observed, expected, strict=True))
    )


def parse_plot_cases(saved: object) -> list[dict[str, Any]]:
    """Check case, prefix and metric inventories before comparing numeric results."""
    cases = saved.get("cases") if isinstance(saved, dict) and isinstance(saved.get("reference"), dict) else None
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases) or [case.get("name") for case in cases] != list(CASE_NAMES):
        message = "Plot fixture provenance or case inventory changed"
        raise ValueError(message)
    for case in cases:
        prefixes = case.get("prefixes")
        if not isinstance(prefixes, list) or len(prefixes) != len(PREFIXES):
            message = "Plot fixture prefix inventory changed"
            raise ValueError(message)
        for prefix, length in zip(prefixes, PREFIXES, strict=True):
            count = prefix.get("draws_per_chain") if isinstance(prefix, dict) else None
            if not isinstance(count, int) or isinstance(count, bool) or count != length:
                message = "Plot fixture prefix inventory changed"
                raise ValueError(message)
            if (
                not isinstance(prefix.get("ranks"), list)
                or not all(isinstance(prefix.get(key), dict) for key in ("estimates", "unavailable", "intervals"))
                or prefix["estimates"].keys() != ESS["METRICS"]
            ):
                message = f"{case['name']}: rank, availability, or metric inventory changed"
                raise ValueError(message)
    return cases


def verify_fixture(saved: dict[str, Any]) -> None:
    """Keep provenance, case/prefix inventories, ranks, errors, and metrics fixed."""
    cases = parse_plot_cases(saved)
    expected = fixture()
    if saved["reference"] != expected["reference"]:
        message = "Plot fixture provenance or case inventory changed"
        raise ValueError(message)
    for case, fresh in zip(cases, expected["cases"], strict=True):
        for prefix, oracle in zip(case["prefixes"], fresh["prefixes"], strict=True):
            if (
                not matches_ranks(prefix["ranks"], oracle["ranks"])
                or prefix["unavailable"] != oracle["unavailable"]
                or prefix["estimates"].keys() != oracle["estimates"].keys()
            ):
                message = f"{case['name']}: rank, availability, or metric inventory changed"
                raise ValueError(message)
            intervals = prefix.get("intervals")
            if (
                not isinstance(intervals, dict)
                or intervals.keys() != oracle["intervals"].keys()
                or any(not matches_numeric_row(intervals[label], bounds) for label, bounds in oracle["intervals"].items())
            ):
                message = f"{case['name']} prefix {prefix['draws_per_chain']}: quantile intervals changed"
                raise ValueError(message)
            for metric, value in prefix["estimates"].items():
                check_number(value, oracle["estimates"][metric], f"{case['name']} prefix {prefix['draws_per_chain']} {metric}")
        sys.stdout.write(f"Verified prefixes for {case['name']}\n")


def report_label(row: object, field: str) -> str:
    """Check printable labels before comparing identities or reporting success."""
    value = row.get(field) if isinstance(row, dict) else None
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or (field == "chain_id" and value.strip() == "pooled reference"):
        message = f"invalid plot report structure (invalid {field})"
        raise ValueError(message)
    return value


def verify_report_inventory(report: dict[str, Any]) -> None:
    """Check conventions, run and chain identities, draws and prefix inventories."""
    conventions = {
        "schema_version": 2,
        "workflow": "rank_ess_efficiency_v1",
        "rank_convention": "one_based_average_ties_all_original_prefix_draws_signed_zero_equal",
        "split_convention": "first_and_last_floor_N_over_2",
        "quantile_convention": "linear_type_7_all_original_prefix_draws",
    }
    if type(report.get("schema_version")) is not int or any(report.get(key) != value for key, value in conventions.items()):
        message = "Unsupported plot report schema or conventions"
        raise ValueError(message)
    lengths = report.get("prefixes")
    if not isinstance(lengths, list) or not lengths or any(not isinstance(length, int) or isinstance(length, bool) or length < 4 for length in lengths):
        message = "Report requires a nonempty positive prefix inventory"
        raise ValueError(message)
    if lengths != sorted(set(lengths)):
        message = "Report prefix inventory must be unique and increasing"
        raise ValueError(message)
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs or len({report_label(run, "run_id") for run in runs}) != len(runs):
        message = "Report requires nonempty uniquely identified runs"
        raise ValueError(message)
    for run in runs:
        report_label(run, "scenario")
        chains = run["chains"]
        identities = [report_label(chain, "chain_id") for chain in chains]
        if len(chains) < 2 or run["chain_identity"] != "original_unsplit" or len(set(identities)) != len(chains):
            message = "Report requires distinct original chains"
            raise ValueError(message)
        if any(len(chain["draws"]) != lengths[-1] for chain in chains) or any(
            not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) for chain in chains for value in chain["draws"]
        ):
            message = "Report chains must be finite and match the full prefix length"
            raise ValueError(message)
        if [prefix["samples_per_chain"] for prefix in run["prefixes"]] != lengths:
            message = "Run prefix inventory disagrees with report"
            raise ValueError(message)
        for prefix in run["prefixes"]:
            if [report_label(row, "chain_id") for row in prefix["ranks"]] != identities:
                message = "Rank rows do not preserve original chain identity"
                raise ValueError(message)
            if [quantile["probability"] for quantile in prefix["quantiles"]] != [probability for _, probability in ESS["QUANTILES"]]:
                message = "Unsupported report quantile inventory"
                raise ValueError(message)


def verify_report_metric(result: object, oracle: dict[str, Any], metric: str, context: str) -> None:
    """Check numeric results and unavailable reasons against one oracle metric."""
    expected_error = oracle["unavailable"].get(metric)
    parsed = parse_estimate(result, f"{context} {metric}")
    if isinstance(parsed, _Unavailable):
        if expected_error is None or parsed.reason != expected_error:
            message = f"{context} {metric}: unavailable reason disagrees"
            raise ValueError(message)
    elif isinstance(parsed, _Estimated):
        if expected_error is not None:
            message = f"{context} {metric}: unavailable reason disagrees"
            raise ValueError(message)
        if parsed.value <= 0:
            message = f"{context} {metric}: available ESS and MCSE must be positive"
            raise ValueError(message)
        check_number(parsed.value, oracle["estimates"][metric], f"{context} {metric}")
    else:
        assert_never(parsed)


def verify_report(report: dict[str, Any]) -> None:
    """Cross-check the exported Rust estimates, not a notebook reimplementation."""
    verify_report_inventory(report)
    for run in report["runs"]:
        for prefix in run["prefixes"]:
            length = prefix["samples_per_chain"]
            chains = [chain["draws"][:length] for chain in run["chains"]]
            oracle = reference(chains)
            if any(name in oracle["unavailable"] for name in ("q05_ess", "q95_ess")):
                oracle["unavailable"]["tail_ess"] = "component_unavailable"
            ranks = [chain["ranks"] for chain in prefix["ranks"]]
            if not matches_ranks(ranks, oracle["ranks"]):
                message = f"{run['scenario']} prefix {length}: ranks disagree"
                raise ValueError(message)
            metrics = {
                "mean_ess": prefix["ess"]["mean"]["estimate"],
                "bulk_ess": prefix["ess"]["bulk"]["estimate"],
                "tail_ess": prefix["ess"]["tail"]["estimate"],
                "mean_mcse": prefix["mean_mcse"],
            }
            for (label, _), quantile in zip(ESS["QUANTILES"], prefix["quantiles"], strict=True):
                metrics[f"{label}_ess"] = quantile["ess"]["estimate"]
                metrics[f"{label}_mcse"] = quantile["mcse"]
                if f"{label}_mcse" not in oracle["unavailable"]:
                    check_number(quantile["quantile"], oracle["estimates"][f"{label}_value"], f"{run['scenario']} {label} value")
                    if not matches_numeric_row(quantile.get("interval"), oracle["intervals"][label]):
                        message = f"{run['scenario']} prefix {length}: {label} interval disagrees with the selected order statistics"
                        raise ValueError(message)
                elif quantile["quantile"] is not None or quantile["interval"] is not None:
                    message = f"{run['scenario']} {label}: unavailable quantile retains a point or interval"
                    raise ValueError(message)
            for metric, result in metrics.items():
                verify_report_metric(result, oracle, metric, f"{run['scenario']} prefix {length}")
            for label, component in (("q05", "lower"), ("q95", "upper")):
                result = prefix["ess"]["tail"][component]["estimate"]
                # Validate each duplicate independently because True compares equal to 1.
                parse_estimate(result, f"{run['scenario']} prefix {length} {component} tail ESS")
                if result != metrics[f"{label}_ess"]:
                    message = f"{run['scenario']} prefix {length}: tail component disagrees with quantile ESS"
                    raise ValueError(message)
        sys.stdout.write(f"Verified exported ranks and precision: {run['scenario']}\n")


def verify_report_file(path: Path) -> None:
    """Normalize malformed JSON report structures at the external input boundary."""
    try:
        verify_report(json.loads(path.read_bytes()))
    except ValueError as error:
        message = f"{path}: {error}"
        raise ValueError(message) from error
    except (AttributeError, KeyError, OverflowError, TypeError) as error:
        message = f"{path}: invalid plot report structure ({error})"
        raise ValueError(message) from error


def main() -> None:
    """Check exact oracle versions before verifying or emitting evidence."""
    if platform.python_version() != VERSIONS["python"] or any(version(name) != VERSIONS[name] for name in ("arviz", "numpy", "scipy")):
        message = "Plot oracle requires Python 3.13.7, ArviZ 0.22.0, NumPy 2.2.6, SciPy 1.16.2"
        raise ValueError(message)
    if sys.argv[1:] == ["--emit"]:
        sys.stdout.buffer.write((json.dumps(fixture(), indent=2, allow_nan=False) + "\n").encode("utf-8"))
    elif len(sys.argv) == 3 and sys.argv[1] == "--report":
        verify_report_file(Path(sys.argv[2]))
    elif len(sys.argv) == 1:
        path = FIXTURES / "diagnostic_plots.json"
        try:
            verify_fixture(json.loads(path.read_bytes()))
        except EssInputError:
            raise
        except ValueError as error:
            message = f"{path}: {error}"
            raise ValueError(message) from error
    else:
        message = "Use no arguments, --emit, or --report PATH"
        raise ValueError(message)


def cli() -> int:
    """Report ordinary input failures on stderr with a nonzero exit status."""
    try:
        main()
    except (OSError, PackageNotFoundError, ValueError, EssDrawTypeError) as error:
        sys.stderr.write(f"generate_diagnostic_plots.py: {error}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())

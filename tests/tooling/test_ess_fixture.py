"""ESS evidence integrity checks, independent of the historical oracle environment."""

import hashlib
import io
import json
import math
import runpy
import sys
from copy import deepcopy
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.parametrize(("payload", "reason"), [(b"{", "Expecting property name"), (b"[]", "must be an object"), (None, "required")])
def test_combined_rhat_cli_reports_fixture_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], payload: bytes | None, reason: str
) -> None:
    cli = runpy.run_path(str(FIXTURES / "generate_combined_rhat.py"))["cli"]
    path = tmp_path / "combined_rhat.json"
    if payload is None:
        payload = (FIXTURES / path.name).read_bytes()
        monkeypatch.setattr(cli.__globals__["platform"], "python_version", lambda: "0.0.0")
    path.write_bytes(payload)
    monkeypatch.setitem(cli.__globals__, "FIXTURE", path)
    monkeypatch.setattr(sys, "argv", ["generate_combined_rhat.py"])
    assert cli() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(path) in captured.err
    assert reason in captured.err
    assert "Traceback" not in captured.err
    assert path.read_bytes() == payload


def test_combined_rhat_rejects_unrecognized_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["generate_combined_rhat.py", "--emit"])
    with pytest.raises(SystemExit, match="takes no arguments"):
        runpy.run_path(str(FIXTURES / "generate_combined_rhat.py"), run_name="__main__")


@pytest.mark.parametrize("arguments", [["--unknown"], ["--emit", "extra"]])
def test_ess_cli_rejects_unrecognized_arguments_before_oracle(
    arguments: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["generate_ess.py", *arguments])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(FIXTURES / "generate_ess.py"), run_name="__main__")
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "generate_ess.py: Use no arguments or --emit\n"


@pytest.mark.parametrize("script", ["generate_ess.py", "generate_diagnostic_plots.py"])
def test_missing_oracle_metadata_reports_the_package(script: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cli = runpy.run_path(str(FIXTURES / script))["cli"]

    def missing_metadata(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr(sys, "argv", [script])
    monkeypatch.setattr(cli.__globals__["platform"], "python_version", lambda: "3.13.7")
    monkeypatch.setitem(cli.__globals__, "version", missing_metadata)
    assert cli() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"{script}: ")
    assert "arviz" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("generator", ["ess", "diagnostic_plots"])
def test_json_emit_preserves_lf_under_crlf_translation(generator: str, monkeypatch: pytest.MonkeyPatch) -> None:
    script = f"generate_{generator}.py"
    main = runpy.run_path(str(FIXTURES / script))["main"]
    namespace = main.__globals__
    pins = {"python": "3.13.7", "arviz": "0.22.0", "numpy": "2.2.6", "scipy": "1.16.2"}
    monkeypatch.setattr(namespace["platform"], "python_version", lambda: pins["python"])
    monkeypatch.setitem(namespace, "version", lambda name: pins[name])
    monkeypatch.setitem(namespace, "inputs", list)
    monkeypatch.setitem(namespace, "fixture", lambda: {"cases": []})
    monkeypatch.setattr(sys, "argv", [script, "--emit"])
    with io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="\r\n") as output:
        with monkeypatch.context() as redirect:
            redirect.setattr(sys, "stdout", output)
            main()
        output.flush()
        data = output.buffer.getvalue()
    assert json.loads(data)["cases"] == []
    assert data.endswith(b"\n")
    assert b"\r" not in data


@pytest.mark.parametrize("extra", [True, False])
def test_ess_rejects_metric_inventory_before_oracle(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *, extra: bool) -> None:
    verify = runpy.run_path(str(FIXTURES / "generate_ess.py"))["verify_fixture"]
    retained = json.loads((FIXTURES / "ess.json").read_bytes())
    metrics = retained["cases"][-1]["reference"]
    if extra:
        metrics["unknown"] = 1
    else:
        del metrics["q95_value"]
    monkeypatch.setitem(verify.__globals__, "references", lambda _chains: pytest.fail("oracle called"))
    with pytest.raises(ValueError, match="reference metric inventory"):
        verify(retained)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("change", ["root", "missing", "float_count", "bad_metrics"])
def test_saved_plot_fixture_fails_before_oracle(change: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cli = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))["cli"]
    namespace = cli.__globals__
    retained = json.loads((FIXTURES / "diagnostic_plots.json").read_bytes())
    prefix = retained["cases"][-1]["prefixes"][-1]
    if change == "root":
        retained = []
    elif change == "missing":
        del prefix["ranks"]
    elif change == "float_count":
        prefix["draws_per_chain"] = float(prefix["draws_per_chain"])
    else:
        prefix["estimates"] = None
    path = tmp_path / "diagnostic_plots.json"
    original = json.dumps(retained).encode("utf-8")
    path.write_bytes(original)
    monkeypatch.setitem(namespace, "FIXTURES", tmp_path)
    monkeypatch.setitem(namespace, "fixture", lambda: pytest.fail("oracle called"))
    monkeypatch.setattr(namespace["platform"], "python_version", lambda: namespace["VERSIONS"]["python"])
    monkeypatch.setitem(namespace, "version", lambda name: namespace["VERSIONS"][name])
    monkeypatch.setattr(sys, "argv", ["generate_diagnostic_plots.py"])
    assert cli() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(path) in captured.err
    assert "Traceback" not in captured.err
    assert path.read_bytes() == original


def test_combined_rhat_retains_all_nine_regimes_without_mutation() -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_combined_rhat.py"))
    fixture = json.loads((FIXTURES / "combined_rhat.json").read_bytes())
    original = deepcopy(fixture)
    cases = namespace["parse_cases"](fixture["cases"])
    assert [case.name for case in cases] == [case["name"] for case in fixture["cases"]]
    assert len(fixture["cases"]) == 9
    assert fixture == original


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "unknown", "not_list", "case_null", "missing_name", "unhashable_name", "missing_component", "malformed_chains"]
)
def test_combined_rhat_rejects_incomplete_or_malformed_cases_before_oracle_import(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_combined_rhat.py"))
    fixture = json.loads((FIXTURES / "combined_rhat.json").read_bytes())
    cases = fixture["cases"]
    if change == "missing":
        cases.pop()
    elif change == "duplicate":
        cases.append(deepcopy(cases[0]))
    elif change == "unknown":
        cases[0]["name"] = "unknown"
    elif change == "not_list":
        fixture["cases"] = None
    elif change == "case_null":
        cases[0] = None
    elif change == "missing_name":
        del cases[0]["name"]
    elif change == "unhashable_name":
        cases[0]["name"] = []
    elif change == "missing_component":
        del cases[0]["combined"]
    else:
        cases[0]["chains"] = [None]
    original = deepcopy(fixture)
    monkeypatch.setattr(Path, "read_bytes", lambda _path: json.dumps(fixture).encode("utf-8"))
    monkeypatch.setitem(namespace["main"].__globals__, "version", lambda _name: pytest.fail("case validation must precede the oracle environment"))
    expected_error = TypeError if change == "not_list" else ValueError
    with pytest.raises(expected_error, match="case inventory changed or is malformed"):
        namespace["main"]()
    assert fixture == original


@pytest.mark.parametrize("tolerance", [None, True, False, "5e-13", 0, -1e-13, 5e-12, 1.0, float("nan"), float("inf"), 10**1000])
def test_combined_rhat_rejects_invalid_tolerance_before_oracle_import(monkeypatch: pytest.MonkeyPatch, tolerance: object) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_combined_rhat.py"))
    fixture = json.loads((FIXTURES / "combined_rhat.json").read_bytes())
    fixture["reference"]["relative_tolerance"] = tolerance
    monkeypatch.setattr(Path, "read_bytes", lambda _path: json.dumps(fixture).encode("utf-8"))
    with pytest.raises(ValueError, match="relative tolerance must be a number"):
        namespace["main"]()


def test_combined_rhat_retains_strict_numeric_comparisons() -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_combined_rhat.py"))
    fixture = json.loads((FIXTURES / "combined_rhat.json").read_bytes())
    tolerance = namespace["reference_tolerance"](fixture["reference"]["relative_tolerance"])
    for case in fixture["cases"]:
        for component in ("location", "folded", "combined"):
            expected = case[component]
            actual = float("nan") if expected is None else expected
            namespace["verify_component"](case["name"], component, actual, expected, tolerance)
    with pytest.raises(ValueError, match=r"reference=2\.0"):
        namespace["verify_component"]("drift", "combined", 1.0, 2.0, tolerance)


@pytest.mark.parametrize(
    ("invalid", "expected_error"),
    [(True, TypeError), ("1.0", TypeError), (None, TypeError), (float("nan"), ValueError), (float("inf"), ValueError), (10**1000, ValueError)],
)
@pytest.mark.parametrize("field", ["draw", "reference"])
def test_combined_rhat_parses_numeric_evidence_before_oracle_import(
    invalid: object, expected_error: type[Exception], field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_combined_rhat.py"))
    fixture = json.loads((FIXTURES / "combined_rhat.json").read_bytes())
    if field == "draw":
        fixture["cases"][-1]["chains"][0][0] = invalid
    elif invalid is None:
        # Null is the explicit unavailable alternative, not an invalid reference.
        fixture["cases"][-1]["combined"] = {"value": None}
    else:
        fixture["cases"][-1]["combined"] = invalid
    monkeypatch.setattr(Path, "read_bytes", lambda _path: json.dumps(fixture).encode("utf-8"))
    monkeypatch.setitem(namespace["main"].__globals__, "version", lambda _name: pytest.fail("numeric parsing must precede oracle loading"))
    with pytest.raises(expected_error, match="expected finite numeric draws and positive references"):
        namespace["main"]()


@pytest.mark.parametrize(("script", "parser"), [("generate_combined_rhat.py", "parse_cases"), ("generate_ess.py", "parse_fixture")])
def test_accepted_cases_do_not_alias_mutable_json(script: str, parser: str) -> None:
    namespace = runpy.run_path(str(FIXTURES / script))
    filename = "combined_rhat.json" if script == "generate_combined_rhat.py" else "ess.json"
    fixture = json.loads((FIXTURES / filename).read_bytes())
    parsed = namespace[parser](fixture["cases"] if parser == "parse_cases" else fixture)
    original_draw = parsed[0].chains[0][0]
    fixture["cases"][0]["chains"][0][0] = "changed after parsing"
    fixture["cases"].clear()
    assert parsed[0].chains[0][0] == original_draw
    assert isinstance(parsed, tuple)
    assert isinstance(parsed[0].chains, tuple)
    assert isinstance(parsed[0].chains[0], tuple)


@pytest.mark.parametrize("contents", [None, b"{broken JSON", b"\xffnot utf-8"])
def test_plot_cli_reports_input_errors_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], contents: bytes | None
) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    main_globals = namespace["main"].__globals__
    reference = namespace["VERSIONS"]
    monkeypatch.setattr(main_globals["platform"], "python_version", lambda: reference["python"])
    monkeypatch.setitem(main_globals, "version", lambda name: reference[name])
    report = tmp_path / "report with spaces.json"
    if contents is not None:
        report.write_bytes(contents)
    monkeypatch.setattr(main_globals["sys"], "argv", ["generate_diagnostic_plots.py", "--report", str(report)])
    assert namespace["cli"]() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("generate_diagnostic_plots.py: ")
    assert "Traceback" not in captured.err
    if contents is None:
        assert repr(str(report)) in captured.err
        assert not report.exists()
    else:
        assert str(report) in captured.err
        if contents == b"{broken JSON":
            assert "Expecting property name" in captured.err
        else:
            assert "decode" in captured.err
        assert report.read_bytes() == contents


@pytest.fixture
def verifier(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, Any]]:
    """Keep a fixed oracle response while mutating only the evidence under test."""
    namespace = runpy.run_path(str(FIXTURES / "generate_ess.py"))
    fixture = json.loads((FIXTURES / "ess.json").read_bytes())
    original = deepcopy(fixture)

    def reference_values(chains: tuple[tuple[float, ...], ...]) -> dict[str, float | None]:
        reference = next(case["reference"] for case in original["cases"] if case["chains"] == [list(chain) for chain in chains])
        assert isinstance(reference, dict)
        values: dict[str, float | None] = {}
        for metric, value in reference.items():
            assert isinstance(metric, str)
            assert value is None or isinstance(value, float)
            values[metric] = value
        return values

    verify = namespace["verify_fixture"]
    monkeypatch.setitem(verify.__globals__, "references", reference_values)
    return verify, fixture


def test_complete_evidence_is_verified(verifier: tuple[Any, dict[str, Any]], capsys: pytest.CaptureFixture[str]) -> None:
    verify, fixture = verifier
    before = deepcopy(fixture)
    verify(fixture)
    assert fixture == before
    assert capsys.readouterr().out.splitlines() == [f"Verified {case['name']}" for case in fixture["cases"]]


@pytest.mark.parametrize("metric_change", ["missing", "unknown"])
def test_metric_inventory_is_complete_even_for_unavailable_results(verifier: tuple[Any, dict[str, Any]], metric_change: str) -> None:
    verify, fixture = verifier
    constant = next(case for case in fixture["cases"] if case["name"] == "constant")
    if metric_change == "missing":
        del constant["reference"]["mean_ess"]
    else:
        constant["reference"]["unknown_ess"] = 1.0
    with pytest.raises(ValueError, match="constant: reference metric inventory changed"):
        verify(fixture)


@pytest.mark.parametrize("field", ["python_version", "numpy_version", "scipy_version", "version", "relative_tolerance", "absolute_tolerance", "source"])
def test_provenance_and_tolerances_are_fixed(verifier: tuple[Any, dict[str, Any]], field: str) -> None:
    verify, fixture = verifier
    fixture["reference"][field] = "changed"
    with pytest.raises(ValueError, match="provenance or tolerances changed"):
        verify(fixture)


@pytest.mark.parametrize("case_change", ["missing", "duplicate"])
def test_case_inventory_is_complete(verifier: tuple[Any, dict[str, Any]], case_change: str) -> None:
    verify, fixture = verifier
    if case_change == "missing":
        fixture["cases"].pop()
    else:
        fixture["cases"].append(deepcopy(fixture["cases"][0]))
    with pytest.raises(ValueError, match="case inventory changed"):
        verify(fixture)


def test_reference_drift_still_fails(verifier: tuple[Any, dict[str, Any]]) -> None:
    verify, fixture = verifier
    fixture["cases"][0]["reference"]["mean_ess"] *= 2.0
    with pytest.raises(ValueError, match="independent mean_ess: actual="):
        verify(fixture)


def test_plot_fixture_uses_the_accepted_ess_inputs_before_calling_oracles(monkeypatch: pytest.MonkeyPatch) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    source = json.loads((FIXTURES / "ess.json").read_bytes())
    source["cases"][-1]["chains"][0][0] = True
    monkeypatch.setattr(Path, "read_bytes", lambda _path: json.dumps(source).encode("utf-8"))
    monkeypatch.setitem(namespace["fixture"].__globals__, "reference", lambda _chains: pytest.fail("parse retained inputs before computing prefixes"))
    with pytest.raises(TypeError, match="expected a finite number"):
        namespace["fixture"]()


@pytest.mark.parametrize("arguments", [[], ["--emit"]])
@pytest.mark.parametrize("invalid", [True, None, "bad JSON"])
def test_plot_cli_names_bad_retained_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], arguments: list[str], invalid: object
) -> None:
    cli = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))["cli"]
    namespace = cli.__globals__
    source = json.loads((FIXTURES / "ess.json").read_bytes())
    source["cases"][-1]["chains"][0][0] = invalid
    path = tmp_path / "ess.json"
    data = b"{" if invalid == "bad JSON" else json.dumps(source).encode("utf-8")
    path.write_bytes(data)
    (tmp_path / "diagnostic_plots.json").write_bytes((FIXTURES / "diagnostic_plots.json").read_bytes())
    monkeypatch.setitem(namespace, "FIXTURES", tmp_path)
    monkeypatch.setitem(namespace, "reference", lambda _chains: pytest.fail("oracle called"))
    monkeypatch.setattr(namespace["platform"], "python_version", lambda: namespace["VERSIONS"]["python"])
    monkeypatch.setitem(namespace, "version", lambda name: namespace["VERSIONS"][name])
    monkeypatch.setattr(sys, "argv", ["generate_diagnostic_plots.py", *arguments])
    assert cli() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(path) in captured.err
    assert "diagnostic_plots.json" not in captured.err
    assert "Traceback" not in captured.err
    assert path.read_bytes() == data


@pytest.mark.parametrize("case_name", ["independent", "counts"])
def test_plot_fixture_rejects_short_selected_cases_before_any_oracle(
    case_name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    source = json.loads((FIXTURES / "ess.json").read_bytes())
    minimum_draws = max(namespace["PREFIXES"])
    selected = next(case for case in source["cases"] if case["name"] == case_name)
    selected["chains"] = [chain[: minimum_draws - 1] for chain in selected["chains"]]
    monkeypatch.setattr(Path, "read_bytes", lambda _path: json.dumps(source).encode("utf-8"))
    monkeypatch.setitem(namespace["fixture"].__globals__, "reference", lambda _chains: pytest.fail("check every selected case before computing any prefix"))
    with pytest.raises(ValueError, match=rf"{case_name}: plot prefixes require at least {minimum_draws} draws per chain"):
        namespace["fixture"]()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("draw_count", [31, 64])
def test_plot_fixture_preserves_exact_prefix_inputs_and_evidence(draw_count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    source = json.loads((FIXTURES / "ess.json").read_bytes())
    saved = json.loads((FIXTURES / "diagnostic_plots.json").read_bytes())
    assert saved["reference"]["source_sha256"] == hashlib.sha256((FIXTURES / "ess.json").read_bytes()).hexdigest()
    originals = {case["name"]: case["chains"] for case in source["cases"]}
    for case in source["cases"]:
        if case["name"] in namespace["CASE_NAMES"]:
            case["chains"] = [chain[:draw_count] for chain in case["chains"]]
            assert all(len(chain) == draw_count for chain in case["chains"])
    expected = [(case["name"], prefix) for case in saved["cases"] for prefix in case["prefixes"]]
    calls = []
    source_bytes = (json.dumps(source) + "\r\n").encode("utf-8")
    reads = 0

    def read_source(path: Path) -> bytes:
        nonlocal reads
        assert path == FIXTURES / "ess.json"
        reads += 1
        return source_bytes if reads == 1 else source_bytes + b"\n"

    def reference(chains: list[list[float]]) -> dict[str, Any]:
        name, prefix = expected[len(calls)]
        assert chains == [chain[: prefix["draws_per_chain"]] for chain in originals[name]]
        calls.append(chains)
        return {key: deepcopy(value) for key, value in prefix.items() if key != "draws_per_chain"}

    monkeypatch.setattr(Path, "read_bytes", read_source)
    monkeypatch.setitem(namespace["fixture"].__globals__, "reference", reference)
    generated = namespace["fixture"]()
    assert reads == 1
    saved["reference"]["source_sha256"] = hashlib.sha256(source_bytes).hexdigest()
    assert generated == saved
    assert len(calls) == len(expected)


@pytest.mark.parametrize(
    ("invalid", "expected_error"),
    [(True, TypeError), ("1.0", TypeError), (float("nan"), ValueError), (float("inf"), ValueError), (10**1000, ValueError)],
)
@pytest.mark.parametrize("field", ["draw", "reference"])
def test_ess_rejects_malformed_numbers_before_any_oracle_or_success_output(
    invalid: object, expected_error: type[Exception], field: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_ess.py"))
    fixture = json.loads((FIXTURES / "ess.json").read_bytes())
    if field == "draw":
        fixture["cases"][-1]["chains"][0][0] = invalid
    else:
        fixture["cases"][-1]["reference"]["mean_ess"] = invalid
    monkeypatch.setitem(namespace["verify_fixture"].__globals__, "references", lambda _chains: pytest.fail("parse every case before evaluating the oracle"))
    with pytest.raises(expected_error, match="expected a finite number"):
        namespace["verify_fixture"](fixture)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "raw",
    [
        {"status": "estimated", "value": True},
        {"status": "estimated", "value": None},
        {"status": "estimated", "value": 1.0, "reason": "unavailable"},
        {"status": "estimated", "value": float("nan")},
        {"status": "estimated", "value": 10**1000},
        {"status": "unavailable", "value": 1.0, "reason": "unavailable"},
        {"status": "unavailable", "value": None, "reason": True},
        {"status": "unavailable", "value": None, "reason": "  "},
        {"status": "unknown", "value": 1.0},
    ],
)
def test_report_scalar_parser_rejects_contradictory_alternatives(raw: object) -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    with pytest.raises(ValueError, match="test metric:"):
        namespace["parse_estimate"](raw, "test metric")


def test_report_scalar_parser_preserves_both_legal_alternatives() -> None:
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    estimated = namespace["parse_estimate"]({"status": "estimated", "value": 1.25}, "test metric")
    unavailable = namespace["parse_estimate"]({"status": "unavailable", "value": None, "reason": "ConstantSamples"}, "test metric")
    assert isinstance(estimated, namespace["_Estimated"])
    assert estimated.value == 1.25
    assert isinstance(unavailable, namespace["_Unavailable"])
    assert unavailable.reason == "ConstantSamples"


@pytest.mark.parametrize("corruption", [None, "provenance", "rank", "boolean_rank", "interval", "prefix", "metric", "value", "availability"])
def test_plot_prefix_evidence_rejects_drift(monkeypatch: pytest.MonkeyPatch, corruption: str | None) -> None:
    """Preserve the oracle response while altering one retained-evidence contract."""
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    fixture = json.loads((FIXTURES / "diagnostic_plots.json").read_bytes())
    original = deepcopy(fixture)
    verify = namespace["verify_fixture"]
    monkeypatch.setitem(verify.__globals__, "fixture", lambda: deepcopy(original))
    prefix = fixture["cases"][0]["prefixes"][0]
    if corruption == "provenance":
        fixture["reference"]["source_sha256"] = "changed"
    elif corruption == "rank":
        prefix["ranks"][0][0] += 1
    elif corruption == "boolean_rank":
        row = next(row for row in prefix["ranks"] if 1 in row)
        row[row.index(1)] = True
    elif corruption == "interval":
        prefix["intervals"]["q05"].reverse()
    elif corruption == "prefix":
        prefix["draws_per_chain"] += 1
    elif corruption == "metric":
        del prefix["estimates"]["bulk_ess"]
    elif corruption == "value":
        prefix["estimates"]["mean_mcse"] *= 2
    elif corruption == "availability":
        prefix["unavailable"]["bulk_ess"] = "ConstantSamples"
    if corruption is None:
        verify(fixture)
        assert fixture == original
    else:
        expected = {
            "provenance": "provenance or case inventory changed",
            "rank": "rank, availability, or metric inventory changed",
            "boolean_rank": "rank, availability, or metric inventory changed",
            "interval": "quantile intervals changed",
            "prefix": "prefix inventory changed",
            "metric": "rank, availability, or metric inventory changed",
            "value": "mean_mcse: actual=",
            "availability": "rank, availability, or metric inventory changed",
        }
        with pytest.raises(ValueError, match=expected[corruption]):
            verify(fixture)


@pytest.fixture
def report_verifier(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, Any]]:
    """Use retained independent responses to test the report verification boundary."""
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    original = json.loads((FIXTURES / "ess.json").read_bytes())["cases"][0]["chains"]
    references = json.loads((FIXTURES / "diagnostic_plots.json").read_bytes())["cases"][0]["prefixes"]

    def reference(chains: list[list[float]]) -> dict[str, Any]:
        length = len(chains[0])
        assert chains == [chain[:length] for chain in original]
        return deepcopy(next(prefix for prefix in references if prefix["draws_per_chain"] == length))

    def estimate(value: float) -> dict[str, Any]:
        return {"status": "estimated", "value": value}

    prefixes = []
    for oracle in references:
        values = oracle["estimates"]
        quantiles: list[dict[str, Any]] = [
            {
                "probability": probability,
                "ess": {"estimate": estimate(values[f"{label}_ess"])},
                "mcse": estimate(values[f"{label}_mcse"]),
                "quantile": values[f"{label}_value"],
                "interval": oracle["intervals"][label].copy(),
            }
            for label, probability in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95))
        ]
        ess = {name: {"estimate": estimate(values[f"{name}_ess"])} for name in ("mean", "bulk", "tail")}
        ess["tail"].update(lower=deepcopy(quantiles[0]["ess"]), upper=deepcopy(quantiles[2]["ess"]))
        prefixes.append(
            {
                "samples_per_chain": oracle["draws_per_chain"],
                "ranks": [{"chain_id": f"chain-{index}", "ranks": ranks} for index, ranks in enumerate(oracle["ranks"])],
                "ess": ess,
                "mean_mcse": estimate(values["mean_mcse"]),
                "quantiles": quantiles,
            }
        )
    report = {
        "schema_version": 2,
        "workflow": "rank_ess_efficiency_v1",
        "rank_convention": "one_based_average_ties_all_original_prefix_draws_signed_zero_equal",
        "split_convention": "first_and_last_floor_N_over_2",
        "quantile_convention": "linear_type_7_all_original_prefix_draws",
        "prefixes": [7, 16, 31],
        "runs": [
            {
                "run_id": "independent",
                "scenario": "independent",
                "chain_identity": "original_unsplit",
                "chains": [{"chain_id": f"chain-{index}", "draws": chain[:31]} for index, chain in enumerate(original)],
                "prefixes": prefixes,
            }
        ],
    }
    verify = namespace["verify_report"]
    monkeypatch.setitem(verify.__globals__, "reference", reference)
    return verify, report


@pytest.mark.parametrize("metric", ["mean_mcse", "q05_mcse", "mean_ess", "tail_ess"])
@pytest.mark.parametrize("value", [0.0, -1e-14])
def test_positive_report_metrics_cannot_cross_zero_within_tolerance(metric: str, value: float) -> None:
    verify = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))["verify_report_metric"]
    oracle = {"estimates": {metric: 1e-14}, "unavailable": {}}
    verify({"status": "estimated", "value": 1e-14}, oracle, metric, "tiny")
    with pytest.raises(ValueError, match=rf"tiny {metric}.*positive"):
        verify({"status": "estimated", "value": value}, oracle, metric, "tiny")


@pytest.mark.parametrize("kind", ["run", "chain", "rank"])
@pytest.mark.parametrize("invalid", [None, False, 1, "", "  ", [], "missing"])
def test_exported_report_requires_string_identities_before_oracle(
    report_verifier: tuple[Any, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, kind: str, invalid: object
) -> None:
    verify, report = report_verifier
    monkeypatch.setitem(verify.__globals__, "reference", lambda _chains: pytest.fail("oracle called"))
    run = report["runs"][0]
    row = {"run": run, "chain": run["chains"][0], "rank": run["prefixes"][-1]["ranks"][0]}[kind]
    key = "run_id" if kind == "run" else "chain_id"
    if invalid == "missing":
        del row[key]
    else:
        row[key] = invalid
    with pytest.raises(ValueError, match=key):
        verify(report)


def test_exported_report_rejects_pooled_label_even_when_ranks_agree(report_verifier: tuple[Any, dict[str, Any]]) -> None:
    verify, report = report_verifier
    run = report["runs"][0]
    run["chains"][0]["chain_id"] = " pooled reference "
    for prefix in run["prefixes"]:
        prefix["ranks"][0]["chain_id"] = " pooled reference "
    with pytest.raises(ValueError, match="chain_id"):
        verify(report)


def test_report_tail_cannot_substitute_boolean_for_one(report_verifier: tuple[Any, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    verify, report = report_verifier
    reference = verify.__globals__["reference"]

    def unit_lower_ess(chains: list[list[float]]) -> dict[str, Any]:
        oracle: dict[str, Any] = reference(chains)
        oracle["estimates"]["q05_ess"] = 1.0
        oracle["estimates"]["tail_ess"] = 1.0
        return oracle

    monkeypatch.setitem(verify.__globals__, "reference", unit_lower_ess)
    prefix = report["runs"][0]["prefixes"][0]
    prefix["quantiles"][0]["ess"]["estimate"]["value"] = 1.0
    prefix["ess"]["tail"]["estimate"]["value"] = 1.0
    prefix["ess"]["tail"]["lower"]["estimate"]["value"] = True
    with pytest.raises(ValueError, match=r"lower tail ESS.*finite number"):
        verify(report)


def test_exported_report_verification_checks_every_prefix(report_verifier: tuple[Any, dict[str, Any]], capsys: pytest.CaptureFixture[str]) -> None:
    verify, report = report_verifier
    before = deepcopy(report)
    verify(report)
    assert report == before
    assert capsys.readouterr().out == "Verified exported ranks and precision: independent\n"


@pytest.mark.parametrize("version", [1, 2.0])
def test_exported_report_requires_integer_schema_two(report_verifier: tuple[Any, dict[str, Any]], version: object) -> None:
    verify, report = report_verifier
    report["schema_version"] = version
    with pytest.raises(ValueError, match="Unsupported plot report schema"):
        verify(report)


@pytest.mark.parametrize("change", ["absent", "null", "reversed", "shifted", "truncated", "nonfinite"])
def test_exported_report_rejects_invalid_quantile_intervals(report_verifier: tuple[Any, dict[str, Any]], change: str) -> None:
    """Changing the order statistics must fail even when the reported MCSE stays correct."""
    verify, report = report_verifier
    quantile = report["runs"][0]["prefixes"][0]["quantiles"][0]
    low, high = quantile.pop("interval")
    if change != "absent":
        quantile["interval"] = {
            "null": None,
            "reversed": [high, low],
            "shifted": [low + 1, high + 1],
            "truncated": [low],
            "nonfinite": [low, math.inf],
        }[change]
    with pytest.raises(ValueError, match="q05 interval"):
        verify(report)


def test_exported_report_rejects_boolean_in_place_of_rank_one(report_verifier: tuple[Any, dict[str, Any]]) -> None:
    verify, report = report_verifier
    rows = report["runs"][0]["prefixes"][0]["ranks"]
    ranks = next(row["ranks"] for row in rows if 1 in row["ranks"])
    ranks[ranks.index(1)] = True
    with pytest.raises(ValueError, match="ranks disagree"):
        verify(report)


@pytest.mark.parametrize("scenario", ["  ", "first\nsecond", 1, False, None])
def test_plot_report_rejects_invalid_scenario_before_verifying_any_run(
    report_verifier: tuple[Any, dict[str, Any]], capsys: pytest.CaptureFixture[str], scenario: object
) -> None:
    verify, report = report_verifier
    second = deepcopy(report["runs"][0])
    second.update(run_id="second", scenario=scenario)
    report["runs"].append(second)
    with pytest.raises(ValueError, match="invalid scenario"):
        verify(report)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "corruption",
    [
        None,
        "root_list",
        "root_null",
        "run_null",
        "missing_id",
        "unhashable_id",
        "missing_scenario",
        "chains_null",
        "missing_metric",
        "metric_null",
        "huge_draw",
    ],
)
def test_plot_report_cli_handles_json_structures(
    report_verifier: tuple[Any, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], corruption: str | None
) -> None:
    verify, report = report_verifier
    namespace = runpy.run_path(str(FIXTURES / "generate_diagnostic_plots.py"))
    main_globals = namespace["main"].__globals__
    reference = namespace["VERSIONS"]
    monkeypatch.setattr(main_globals["platform"], "python_version", lambda: reference["python"])
    monkeypatch.setitem(main_globals, "version", lambda name: reference[name])
    monkeypatch.setitem(main_globals, "verify_report", verify)
    payload: object = report
    run = report["runs"][0]
    if corruption == "root_list":
        payload = []
    elif corruption == "root_null":
        payload = None
    elif corruption == "run_null":
        report["runs"] = [None]
    elif corruption == "missing_id":
        del run["run_id"]
    elif corruption == "unhashable_id":
        run["run_id"] = []
    elif corruption == "missing_scenario":
        del run["scenario"]
    elif corruption == "chains_null":
        run["chains"] = None
    elif corruption == "missing_metric":
        del run["prefixes"][0]["ess"]
    elif corruption == "metric_null":
        run["prefixes"][0]["mean_mcse"] = None
    elif corruption == "huge_draw":
        run["chains"][0]["draws"][0] = 10**1000
    path = tmp_path / "report with spaces.json"
    original = json.dumps(payload).encode("utf-8")
    path.write_bytes(original)
    monkeypatch.setattr(main_globals["sys"], "argv", ["generate_diagnostic_plots.py", "--report", str(path)])
    assert namespace["cli"]() == (0 if corruption is None else 1)
    captured = capsys.readouterr()
    if corruption is None:
        assert captured.out == "Verified exported ranks and precision: independent\n"
        assert captured.err == ""
    else:
        assert captured.out == ""
        assert "invalid plot report structure" in captured.err
        assert str(path) in captured.err
        assert "Traceback" not in captured.err
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("no_runs", "nonempty uniquely identified runs"),
        ("no_prefixes", "nonempty positive prefix inventory"),
        ("unordered_prefixes", "unique and increasing"),
        ("missing_run_prefixes", "Run prefix inventory"),
        ("dropped_prefix", "Run prefix inventory"),
        ("short_chain", "full prefix length"),
        ("nonfinite_chain", "finite"),
        ("wrong_quantile", "quantile inventory"),
        ("unavailable_status", "expected estimated status"),
        ("missing_status", "expected estimated status"),
        ("hidden_quantile_drift", "q05 value"),
    ],
)
def test_exported_report_verification_rejects_incomplete_or_inconsistent_evidence(
    report_verifier: tuple[Any, dict[str, Any]], corruption: str, message: str
) -> None:
    verify, report = report_verifier
    run = report["runs"][0]
    prefix = run["prefixes"][0]
    if corruption == "no_runs":
        report["runs"] = []
    elif corruption == "no_prefixes":
        report["prefixes"] = []
    elif corruption == "unordered_prefixes":
        report["prefixes"] = [16, 7, 31]
    elif corruption == "missing_run_prefixes":
        run["prefixes"] = []
    elif corruption == "dropped_prefix":
        run["prefixes"].pop(0)
    elif corruption == "short_chain":
        run["chains"][0]["draws"].pop()
    elif corruption == "nonfinite_chain":
        run["chains"][0]["draws"][0] = float("nan")
    elif corruption == "wrong_quantile":
        prefix["quantiles"][0]["probability"] = 0.1
    elif corruption == "unavailable_status":
        prefix["ess"]["mean"]["estimate"]["status"] = "unavailable"
    elif corruption == "missing_status":
        del prefix["ess"]["mean"]["estimate"]["status"]
    else:
        prefix["quantiles"][0]["mcse"]["status"] = "unavailable"
        prefix["quantiles"][0]["quantile"] = 100.0
    with pytest.raises(ValueError, match=message):
        verify(report)

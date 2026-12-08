"""Tests for release metadata and version synchronization checks."""

import re
import shutil
import tomllib
from pathlib import Path

import pytest
from research_repo_tools.cli import main

ROOT = Path(__file__).resolve().parents[2]
_DOI = "10.5281/zenodo.20033111"
_VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
_GUIDES = (
    "REFERENCES.md",
    "docs/ANALYZING_CHAINS.md",
    "docs/BENCHMARKING.md",
    "docs/RELEASING.md",
    "docs/VALIDATING_PROPOSALS.md",
    "docs/benchmark_distributions.md",
    "docs/code_organization.md",
    "docs/dev/DEVELOPING.md",
    "docs/reviewer_guide.md",
    "docs/roadmap.md",
    "docs/scientific_basis.md",
)


@pytest.fixture(scope="module")
def release_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Validate the common starting metadata before any case changes its copy."""
    root = tmp_path_factory.mktemp("release-template")
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for name in ("Cargo.toml", *manifest["tool"]["research-repo-tools"]["release"]["required-files"]):
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    assert main(["--root", str(root), "release", "check", "--final-release"]) == 0
    return root


@pytest.fixture
def project(release_template: Path, tmp_path: Path) -> Path:
    return shutil.copytree(release_template, tmp_path / "project")


def test_configured_checker_requires_main_source_links(project: Path) -> None:
    path = project / "README.md"
    before = path.read_text(encoding="utf-8")
    stale = before.replace("/blob/main/", f"/blob/v{_VERSION}/")
    assert stale != before
    path.write_text(stale, encoding="utf-8", newline="\n")
    assert main(["--root", str(project), "release", "check", "--final-release"]) == 1


@pytest.mark.parametrize(
    "replacement",
    [_VERSION, "0.0.0"],
)
def test_published_api_references_require_latest(project: Path, replacement: str) -> None:
    readme = project / "README.md"
    before = readme.read_text(encoding="utf-8")
    stale = before.replace("docs.rs/markov-chain-monte-carlo/latest/", f"docs.rs/markov-chain-monte-carlo/{replacement}/", 1)
    assert stale != before
    readme.write_text(stale, encoding="utf-8", newline="\n")
    assert main(["--root", str(project), "release", "check", "--final-release"]) == 1


def test_release_update_preserves_links_and_advances_nested_package_version(project: Path) -> None:
    readme = project / "README.md"
    before = readme.read_text(encoding="utf-8")
    api_links = re.findall(r"https://docs\.rs/markov-chain-monte-carlo/[^/\s)]+/[^\s)]+", before)
    assert len(api_links) == 11
    image_links = re.findall(r"!\[[^\]]*\]\((https://raw\.githubusercontent\.com/[^)]+)\)", before)
    assert re.fullmatch(
        r"https://raw\.githubusercontent\.com/acgetchell/markov-chain-monte-carlo/[0-9a-f]{40}/docs/assets/ising_energy_trace\.png",
        image_links[0],
    )
    if "Complete run evidence" in before or "\nComplete run: `" in before:
        publication = tomllib.loads((ROOT / "tooling/performance-publication.toml").read_text(encoding="utf-8"))
        expected = [f"https://raw.githubusercontent.com/acgetchell/markov-chain-monte-carlo/v{_VERSION}/{publication['svg']}"] if "svg" in publication else []
        assert image_links[1:] == expected
    else:
        assert image_links[1:] == ["https://raw.githubusercontent.com/acgetchell/markov-chain-monte-carlo/v0.5.2/docs/performance/v1/v0.5.2-vs-v0.5.1.svg"]
    for guide in _GUIDES:
        assert f"https://github.com/acgetchell/markov-chain-monte-carlo/blob/main/{guide}" in before
    nested_lock = project / "benches/diagnostic_backends/Cargo.lock"
    nested_packages = tomllib.loads(nested_lock.read_text(encoding="utf-8"))["package"]
    major, minor, patch = _VERSION.split(".")
    next_version = f"{major}.{minor}.{int(patch) + 1}"

    assert (
        main(
            [
                "--root",
                str(project),
                "release",
                "update",
                f"v{next_version}",
                "--previous-release",
                f"v{_VERSION}",
                "--date",
                "2099-01-01",
                "--offline",
            ]
        )
        == 0
    )

    after = readme.read_text(encoding="utf-8")
    assert re.findall(r"!\[[^\]]*\]\((https://raw\.githubusercontent\.com/[^)]+)\)", after) == image_links
    assert tomllib.loads((project / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"] == next_version
    assert re.findall(r"https://docs\.rs/markov-chain-monte-carlo/[^/\s)]+/[^\s)]+", after) == api_links
    assert after == before
    assert tomllib.loads(nested_lock.read_text(encoding="utf-8"))["package"] == [
        {**package, "version": next_version} if package["name"] == "markov-chain-monte-carlo" else package for package in nested_packages
    ]


def test_nested_benchmark_lockfile_requires_current_package_version(project: Path) -> None:
    lockfile = project / "benches/diagnostic_backends/Cargo.lock"
    before = lockfile.read_text(encoding="utf-8")
    stale = before.replace(f'name = "markov-chain-monte-carlo"\nversion = "{_VERSION}"', 'name = "markov-chain-monte-carlo"\nversion = "0.0.0"')
    assert stale != before
    lockfile.write_text(stale, encoding="utf-8", newline="\n")
    assert main(["--root", str(project), "release", "check", "--final-release"]) == 1


def test_consistent_but_wrong_concept_doi_is_rejected(project: Path) -> None:
    for name in ("CITATION.cff", "README.md", "REFERENCES.md"):
        path = project / name
        path.write_text(path.read_text(encoding="utf-8").replace(_DOI, "10.5281/zenodo.12345"), encoding="utf-8", newline="\n")
    assert main(["--root", str(project), "release", "check", "--final-release"]) == 1


@pytest.mark.parametrize(("guide", "reference"), [*((guide, f"v{_VERSION}") for guide in _GUIDES), (_GUIDES[0], "a" * 40)])
def test_active_guides_require_main(project: Path, guide: str, reference: str) -> None:
    readme = project / "README.md"
    before = readme.read_text(encoding="utf-8")
    stale = before.replace(f"/blob/main/{guide}", f"/blob/{reference}/{guide}")
    assert stale != before
    readme.write_text(stale, encoding="utf-8", newline="\n")
    assert main(["--root", str(project), "release", "check", "--final-release"]) == 1


def test_historical_evidence_and_changelog_archives_are_preserved(project: Path) -> None:
    for folder in ("docs/performance/v1", "docs/archives/changelog", "tests/fixtures"):
        directory = project / folder
        directory.mkdir(parents=True)
        (directory / "old.md").write_text(
            'markov-chain-monte-carlo = "0.1.0"\njust performance-release v0.1.0 v0.0.9\n',
            encoding="utf-8",
            newline="\n",
        )
    readme = project / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8")
        + "[evidence](https://github.com/acgetchell/markov-chain-monte-carlo/blob/v1.0.0/docs/performance/v1/v1.0.0-vs-v0.9.0.md)\n",
        encoding="utf-8",
        newline="\n",
    )
    assert main(["--root", str(project), "release", "check", "--final-release"]) == 0

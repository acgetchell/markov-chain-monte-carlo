"""Exercise acquisition commands without timing, fetching or publication."""

import os
import shlex
import stat
from pathlib import Path

import pytest
from research_repo_tools.just_inspect import dry_run
from research_repo_tools.process import run_command

ROOT = Path(__file__).resolve().parents[2]


def test_release_prepares_before_measurement_and_readme_remains_separate() -> None:
    preparation = dry_run(ROOT, "performance-prepare").stderr
    assert "performance prepare tooling/performance-release.toml" in preparation
    assert "git fetch" not in preparation
    measurement = dry_run(ROOT, "performance-release").stderr
    assert measurement.count("performance prepare tooling/performance-release.toml --fetch-tags --allow-git-mutations") == 1
    publication = dry_run(ROOT, "performance-readme").stderr
    assert "performance readme tooling/performance-release.toml" in publication
    assert "performance measure" not in publication
    assert "performance prepare" not in publication
    assert "performance release" not in publication


@pytest.mark.parametrize(
    ("mode", "failed_phase"),
    [("fresh", "none"), ("fresh", "prepare"), ("fresh", "release"), ("prepared", "none"), ("prepared", "release"), ("resume", "none"), ("resume", "release")],
)
def test_release_recipe_stops_on_failure_without_publishing_readme(tmp_path: Path, failed_phase: str, mode: str) -> None:
    """Execute the real Bash recipe with a bounded CLI substitute, never fetching or timing."""
    root = tmp_path / "release with spaces"
    root.mkdir()
    readme = root / "README.md"
    original = b"# Release fixture\r\n"
    readme.write_bytes(original)
    if mode == "prepared":
        plan = root / "target/bench-reports/preparation.json"
        plan.parent.mkdir(parents=True)
        plan.write_bytes(b"reviewed plan\n")
    directory = tmp_path / "fixture bin"
    directory.mkdir()
    launcher = directory / "uv"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'printf "%s\\n" "$*" >> "$PERFORMANCE_COMMAND_LOG"\n'
        'if [[ " $* " == *" performance $PERFORMANCE_FAIL_PHASE "* ]]; then\n'
        '    printf "fixture %s failure\\n" "$PERFORMANCE_FAIL_PHASE" >&2\n'
        "    exit 7\n"
        "fi\n",
        encoding="utf-8",
        newline="\n",
    )
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    log = root / "commands.log"
    result = run_command(
        "just",
        [
            "--no-deps",
            "--justfile",
            str(ROOT / "justfile"),
            "--working-directory",
            str(root),
            "performance-release",
            *(["--resume"] if mode == "resume" else []),
        ],
        cwd=root,
        env=os.environ
        | {
            "PATH": f"{directory}{os.pathsep}{os.environ['PATH']}",
            "PERFORMANCE_COMMAND_LOG": str(log),
            "PERFORMANCE_FAIL_PHASE": failed_phase,
        },
        check=False,
    )
    commands = [shlex.split(line) for line in log.read_text(encoding="utf-8").splitlines()]
    # Preparation and acquisition must observe the same managed Cargo cache.
    for command in commands:
        assert command[:8] == ["run", "--locked", "--group", "dev", "research-repo-tools", "toolchain", "run", "--"]
    phases = [command[command.index("performance") + 1 :] for command in commands]
    selection = ["tooling/performance-release.toml", "--release-intent", "--checkpoint", "target/bench-reports/release-checkpoint"]
    expected = [["prepare", selection[0], "--fetch-tags", "--allow-git-mutations", *selection[1:]]] if mode == "fresh" else []
    if failed_phase != "prepare":
        expected.append(["release", *selection, *(["--resume"] if mode == "resume" else [])])
    assert phases == expected
    assert result.returncode == (0 if failed_phase == "none" else 7), result.stderr
    assert readme.read_bytes() == original

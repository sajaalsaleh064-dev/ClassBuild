"""One command that checks the whole project before submission (Step 12).

    python scripts/final_check.py            # short report
    python scripts/final_check.py --verbose  # also show the output of failed checks

Checks: Python version, installed dependencies, the full unit test suite, the
offline evaluation and the end-to-end test. Every test command runs in a child
process with GROQ_API_KEY set to "" and HF_HUB_OFFLINE=1, so no real API key
is used and nothing is downloaded. Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements.txt"
MIN_PYTHON = (3, 11)
TIMEOUT_SECONDS = 900


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    details: str = field(default="")


def parse_requirements(path: Path = REQUIREMENTS) -> list[tuple[str, str]]:
    """(package name, version spec) pairs; comments and blank lines ignored."""
    packages = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._\-]*)(?:\[[^\]]*\])?\s*(.*)$", line)
        if match:
            packages.append((match.group(1), match.group(2).replace(" ", "")))
    return packages


def child_environment() -> dict:
    env = dict(os.environ)
    env["GROQ_API_KEY"] = ""  # tests never need a real key
    env["HF_HUB_OFFLINE"] = "1"  # never download the embedding model
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(command: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            command, cwd=ROOT, env=child_environment(), capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return 1, f"Timed out after {TIMEOUT_SECONDS} seconds."
    return completed.returncode, (completed.stdout or "") + (completed.stderr or "")


def _last_line(output: str, pattern: str) -> str:
    lines = [l for l in output.splitlines() if re.search(pattern, l)]
    return lines[-1].strip() if lines else ""


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def check_python() -> CheckResult:
    version = ".".join(str(v) for v in sys.version_info[:3])
    ok = sys.version_info[:2] >= MIN_PYTHON
    need = ".".join(map(str, MIN_PYTHON))
    return CheckResult("Python version", ok, f"Python {version}" + ("" if ok else f" (need {need}+)"))


def check_dependencies() -> CheckResult:
    try:
        from packaging.specifiers import SpecifierSet
    except ImportError:  # packaging comes with pip; fall back to presence only
        SpecifierSet = None

    missing, wrong = [], []
    packages = parse_requirements()
    for name, spec in packages:
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if SpecifierSet and spec and installed not in SpecifierSet(spec):
            wrong.append(f"{name} {installed} (needs {spec})")
    if missing or wrong:
        problems = [f"missing: {', '.join(missing)}"] if missing else []
        problems += [f"wrong version: {', '.join(wrong)}"] if wrong else []
        return CheckResult("Dependencies", False, "; ".join(problems),
                           "Run: pip install -r requirements.txt")
    return CheckResult("Dependencies", True, f"{len(packages)} packages installed")


def check_unit_tests() -> CheckResult:
    code, output = run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."])
    ran = _last_line(output, r"^Ran \d+ tests?")
    status = _last_line(output, r"^(OK|FAILED)")
    return CheckResult("Unit tests", code == 0, f"{ran} · {status}".strip(" ·") or "no output", output)


def check_evaluation() -> CheckResult:
    code, output = run([sys.executable, "scripts/run_evaluation.py", "--no-json"])
    line = _last_line(output, r"scenarios passed")
    return CheckResult("Offline evaluation", code == 0, line or "no report", output)


def check_end_to_end() -> CheckResult:
    code, output = run([sys.executable, "-m", "unittest", "tests.test_end_to_end"])
    status = _last_line(output, r"^(OK|FAILED)")
    return CheckResult("End-to-end workflow", code == 0, status or "no output", output)


CHECKS = (
    ("Python version", check_python, False),
    ("Dependencies", check_dependencies, False),
    ("Unit tests", check_unit_tests, True),
    ("Offline evaluation", check_evaluation, True),
    ("End-to-end workflow", check_end_to_end, True),
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Final check of the Mini ClassBuild project.")
    parser.add_argument("--verbose", action="store_true", help="show the output of failed checks")
    args = parser.parse_args(argv)

    print("Mini ClassBuild — final check\n")
    results = []
    dependencies_ok = True
    for name, check, needs_dependencies in CHECKS:
        if needs_dependencies and not dependencies_ok:
            result = CheckResult(name, False, "skipped: install the dependencies first")
        else:
            result = check()
        if name == "Dependencies":
            dependencies_ok = result.passed
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        print(f"[{mark}] {result.name}: {result.summary}")
        if not result.passed and result.details:
            if args.verbose:
                print("\n".join("       " + l for l in result.details.strip().splitlines()[-40:]))
            elif name == "Dependencies":
                print(f"       {result.details}")

    passed = sum(r.passed for r in results)
    print(f"\n{passed}/{len(results)} checks passed.")
    if passed == len(results):
        print("The project is ready to submit.")
        return 0
    if not args.verbose:
        print("Run with --verbose to see why a check failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

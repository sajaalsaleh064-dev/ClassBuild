"""Run the offline evaluation (Step 10).

    python scripts/run_evaluation.py              # report + JSON file
    python scripts/run_evaluation.py --no-json    # report only

Runs the tests listed in evaluation_scenarios.py with the network blocked and
reports every scenario as PASS or FAIL. A scenario passes only if every listed
test was found, ran and passed (a skipped test counts as a failure). Results
are written to evaluation_results/evaluation-<time>.json and latest.json.
Exit code 1 if any scenario fails.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluation_scenarios import CATEGORIES, SCENARIOS  # noqa: E402

DEFAULT_OUTPUT_DIR = ROOT / "evaluation_results"


@contextmanager
def block_network():
    """Any attempt to open a network connection fails immediately.

    Loopback (127.0.0.1 / ::1) stays allowed: on Windows, socket.socketpair()
    connects to 127.0.0.1, and asyncio needs it to start an event loop (which
    Streamlit's AppTest does). Loopback never leaves the machine.
    """
    real_connect, real_create_connection = socket.socket.connect, socket.create_connection
    loopback = {"127.0.0.1", "::1", "localhost"}

    def is_loopback(address) -> bool:
        return isinstance(address, tuple) and bool(address) and address[0] in loopback

    def refuse():
        raise OSError("Network access is blocked during the offline evaluation.")

    def guarded_connect(sock, address):
        if not is_loopback(address):
            refuse()
        return real_connect(sock, address)

    def guarded_create_connection(address, *args, **kwargs):
        if not is_loopback(address):
            refuse()
        return real_create_connection(address, *args, **kwargs)

    saved = (real_connect, real_create_connection)
    socket.socket.connect = guarded_connect
    socket.create_connection = guarded_create_connection
    try:
        yield
    finally:
        socket.socket.connect, socket.create_connection = saved


@contextmanager
def quiet_logging():
    """Keep log lines out of the report; tests that use assertLogs still work."""
    import logging

    root = logging.getLogger()
    saved = (root.handlers[:], logging.lastResort)
    root.handlers = [logging.NullHandler()]
    logging.lastResort = None
    try:
        yield
    finally:
        root.handlers, logging.lastResort = saved


class RecordingResult(unittest.TestResult):
    """Remembers the outcome of every test by id."""

    def __init__(self):
        super().__init__()
        self.outcomes: dict[str, tuple[str, str]] = {}

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes.setdefault(test.id(), ("passed", ""))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes[test.id()] = ("failed", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes[test.id()] = ("error", self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes[test.id()] = ("skipped", reason)

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.outcomes[test.id()] = ("failed", "expected failure is not a pass")

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.outcomes[test.id()] = ("failed", "unexpected success")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.outcomes[test.id()] = ("failed", self._exc_info_to_string(err, test))


def load_tests(test_ids):
    """A suite with every listed test; ids that cannot be loaded are recorded."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    load_errors: dict[str, str] = {}
    for test_id in test_ids:
        try:
            loaded = loader.loadTestsFromName(test_id)
        except Exception as exc:  # module, class or method missing
            load_errors[test_id] = f"could not load: {exc}"
            continue
        if loaded.countTestCases() == 0 or _is_failed_import(loaded):
            load_errors[test_id] = "test not found"
            continue
        suite.addTests(loaded)
    return suite, load_errors


def _is_failed_import(suite) -> bool:
    for test in _flatten(suite):
        if test.__class__.__name__ in ("_FailedTest", "ModuleImportFailure"):
            return True
    return False


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def evaluate(scenarios=SCENARIOS) -> dict:
    test_ids = list(dict.fromkeys(t for s in scenarios for t in s.tests))
    suite, load_errors = load_tests(test_ids)
    result = RecordingResult()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with block_network():
        suite.run(result)

    rows = []
    for scenario in scenarios:
        tests = []
        for test_id in scenario.tests:
            if test_id in load_errors:
                status, detail = "missing", load_errors[test_id]
            else:
                status, detail = result.outcomes.get(test_id, ("missing", "test did not run"))
            tests.append({"id": test_id, "status": status, "detail": detail})
        passed = all(t["status"] == "passed" for t in tests)
        rows.append({
            "number": scenario.number,
            "name": scenario.name,
            "category": scenario.category,
            "checks": scenario.checks,
            "passed": passed,
            "tests": tests,
        })

    passed_count = sum(r["passed"] for r in rows)
    return {
        "app": "Mini ClassBuild",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "network": "blocked",
        "total": len(rows),
        "passed": passed_count,
        "failed": len(rows) - passed_count,
        "tests_run": result.testsRun,
        "categories": {
            c: {"total": sum(r["category"] == c for r in rows),
                "passed": sum(r["category"] == c and r["passed"] for r in rows)}
            for c in CATEGORIES
        },
        "scenarios": rows,
    }


def print_report(report, stream=sys.stdout) -> None:
    current = None
    for row in report["scenarios"]:
        if row["category"] != current:
            current = row["category"]
            print(f"\n{current}", file=stream)
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"  [{mark}] {row['number']:>2}. {row['name']}", file=stream)
        for test in row["tests"]:
            if test["status"] != "passed":
                print(f"         - {test['id']}: {test['status']}", file=stream)
                first = (test["detail"] or "").strip().splitlines()
                if first:
                    print(f"           {first[-1][:200]}", file=stream)
    print(file=stream)
    print(short(report), file=stream)


def short(report) -> str:
    return (f"{report['passed']}/{report['total']} scenarios passed "
            f"({report['tests_run']} tests run, network blocked)")


def write_json(report, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = output_dir / f"evaluation-{stamp}.json"
    text = json.dumps(report, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    (output_dir / "latest.json").write_text(text, encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Mini ClassBuild offline evaluation.")
    parser.add_argument("--no-json", action="store_true", help="do not write result files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="folder for the JSON results (default: evaluation_results/)")
    args = parser.parse_args(argv)

    with quiet_logging():
        report = evaluate()
    print_report(report)
    if not args.no_json:
        path = write_json(report, args.output_dir)
        print(f"Results written to {path}")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main())

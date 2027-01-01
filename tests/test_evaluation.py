"""The evaluation and final-check scripts themselves (Steps 10 and 12)."""

import unittest
from unittest import mock

from scripts import final_check, run_evaluation
from scripts.evaluation_scenarios import CATEGORIES, SCENARIOS, T, Scenario


class ScenarioListTests(unittest.TestCase):
    def test_twenty_five_scenarios_in_nine_categories(self):
        self.assertEqual(len(SCENARIOS), 25)
        self.assertEqual([s.number for s in SCENARIOS], list(range(1, 26)))
        self.assertEqual(len(CATEGORIES), 9)
        self.assertTrue(all(s.tests for s in SCENARIOS))

    def test_every_listed_test_exists(self):
        ids = [t for s in SCENARIOS for t in s.tests]
        _, load_errors = run_evaluation.load_tests(ids)
        self.assertEqual(load_errors, {})


class EvaluateTests(unittest.TestCase):
    def test_missing_test_fails_its_scenario(self):
        scenario = Scenario(1, "Missing", "Outlines", "x", (T + "test_quiz.QuizModelTests.test_does_not_exist",))
        report = run_evaluation.evaluate((scenario,))
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["scenarios"][0]["tests"][0]["status"], "missing")

    def test_passing_scenario(self):
        scenario = Scenario(1, "Grading", "Quizzes", "x", (T + "test_quiz.GradingTests.test_all_correct_is_100",))
        report = run_evaluation.evaluate((scenario,))
        self.assertEqual((report["passed"], report["failed"]), (1, 0))

    def test_network_is_blocked(self):
        import socket

        with run_evaluation.block_network():
            with self.assertRaises(OSError):
                socket.create_connection(("example.com", 443), timeout=1)


class FinalCheckTests(unittest.TestCase):
    def test_requirements_are_parsed(self):
        names = [name for name, _ in final_check.parse_requirements()]
        for package in ("streamlit", "groq", "pydantic", "pypdf", "sentence-transformers"):
            self.assertIn(package, names)

    def test_child_environment_has_no_key(self):
        with mock.patch.dict("os.environ", {"GROQ_API_KEY": "gsk_real"}):
            env = final_check.child_environment()
        self.assertEqual(env["GROQ_API_KEY"], "")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_python_check(self):
        self.assertTrue(final_check.check_python().passed)


if __name__ == "__main__":
    unittest.main()

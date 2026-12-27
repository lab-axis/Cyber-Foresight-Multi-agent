from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from Stage7 import condition_runs
from Stage7.condition_runs import P1, Design, Job, failed_attempts, freeze, load_frozen, run_jobs


class ConditionRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_stored_results_are_checked_and_never_replaced(self) -> None:
        path = self.folder / "records" / "run.json"
        self.assertIsNone(load_frozen(path))
        self.assertEqual(freeze(path, {"stance": 1}), load_frozen(path))
        with self.assertRaises(FileExistsError):
            freeze(path, {"stance": 0})
        path.write_text(json.dumps({**load_frozen(path), "stance": 0}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_frozen(path)

    def test_failed_attempts_are_logged_and_finished_jobs_are_not_repeated(self) -> None:
        calls: list[str] = []

        def generate() -> list[dict[str, int]]:
            calls.append("call")
            if len(calls) == 1:
                raise ValueError("invalid output")
            return [{"stance": 1}]

        jobs = [Job("job", (self.folder / "records" / "run.json",), generate)]
        with mock.patch.object(condition_runs, "server_state", lambda slots: {"slots": slots}):
            self.assertEqual(run_jobs(self.folder, jobs, slots=1), 0)
            self.assertEqual(run_jobs(self.folder, jobs, slots=1), 0)
        self.assertEqual((len(calls), failed_attempts(self.folder)), (2, 1))
        self.assertEqual(load_frozen(jobs[0].paths[0])["attempts"], 2)

    def test_runs_of_compared_conditions_follow_each_other(self) -> None:
        design = Design("example", (("A", P1), ("B", P1)), (42, 43), ("x", "y"))
        self.assertEqual([run[:3] for run in design.runs()][:4], [(42, "x", "A"), (42, "x", "B"), (42, "y", "A"), (42, "y", "B")])
        self.assertEqual(len(design.runs()), 8)


if __name__ == "__main__":
    unittest.main()

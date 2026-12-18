"""Tests for the Claude Code hooks in .claude/hooks (loaded by path: the folder is not a package)."""

import importlib.util
from pathlib import Path
import unittest

HOOKS_DIR = Path(__file__).resolve().parent.parent / ".claude" / "hooks"
PROJECT = "/repo"


def load(name):
    spec = importlib.util.spec_from_file_location(f"claude_hook_{name}", HOOKS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = load("guard")
run_tests = load("run_tests")


def edit(path, tool="Edit", cwd=PROJECT):
    return {"tool_name": tool, "tool_input": {"file_path": path}, "cwd": cwd}


def bash(command):
    return {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": PROJECT}


class GuardFileTests(unittest.TestCase):
    def test_golden_set_is_protected(self):
        self.assertIn("benchmark", guard.check(edit("/repo/generation_golden_set.json"), PROJECT))
        self.assertIsNotNone(guard.check(edit("generation_golden_set.json", tool="Write"), PROJECT))

    def test_generated_directories_are_protected(self):
        for path in ("/repo/storage/index.faiss", "logs/queries.jsonl", "/repo/eval_results/run.json"):
            with self.subTest(path=path):
                self.assertIsNotNone(guard.check(edit(path), PROJECT))

    def test_code_and_docs_can_be_edited(self):
        for path in ("/repo/retrieval.py", "/repo/tests/test_rag.py", "/repo/docs/results/a.md"):
            with self.subTest(path=path):
                self.assertIsNone(guard.check(edit(path), PROJECT))

    def test_a_file_with_the_same_name_elsewhere_is_not_the_benchmark(self):
        self.assertIsNone(guard.check(edit("/repo/docs/generation_golden_set.json"), PROJECT))
        self.assertIsNone(guard.check(edit("/tmp/storage/x"), PROJECT))


class GuardCommandTests(unittest.TestCase):
    def test_full_evaluation_runs_are_left_to_the_user(self):
        for command in ("python evaluate_generation.py --top-k 5",
                        "python3 ./evaluate_generation.py",
                        "python -u -m evaluate_generation",
                        "cd /repo && python3.12 evaluate_generation.py --no-judge"):
            with self.subTest(command=command):
                self.assertIsNotNone(guard.check(bash(command), PROJECT))

    def test_tests_help_and_reading_are_allowed(self):
        for command in ("python -m unittest tests/test_evaluate_generation.py",
                        "python -m unittest discover -s tests",
                        "python evaluate_generation.py --help",
                        "grep -n judge evaluate_generation.py",
                        "python evaluate_retrieval.py --modes hybrid"):
            with self.subTest(command=command):
                self.assertIsNone(guard.check(bash(command), PROJECT))

    def test_other_tools_pass(self):
        self.assertIsNone(guard.check({"tool_name": "Read", "tool_input": {"file_path": "/repo/storage/x"}}, PROJECT))


class RunTestsHookTests(unittest.TestCase):
    def test_runs_only_after_python_edits(self):
        self.assertTrue(run_tests.should_run(edit("/repo/retrieval.py")))
        self.assertFalse(run_tests.should_run(edit("/repo/README.md")))
        self.assertFalse(run_tests.should_run({"tool_name": "Write", "tool_input": {}}))


if __name__ == "__main__":
    unittest.main()

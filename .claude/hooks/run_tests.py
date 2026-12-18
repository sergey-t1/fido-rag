"""Claude Code PostToolUse hook: run the unit tests after the agent edits a Python file.

Reads the hook event (JSON) on stdin. On failure it prints the end of the test output to
stderr and exits with code 2, which shows the failures to Claude; the edit itself has
already happened. Passing tests stay silent.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

TIMEOUT_SECONDS = 120
TAIL_LINES = 40


def should_run(event):
    tool_input = event.get("tool_input") or {}
    path = tool_input.get("file_path") or tool_input.get("path") or ""
    return path.endswith(".py")


def run_tests(project_dir):
    """Return (passed, output) for the unit test suite."""
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
            cwd=project_dir, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, f"unit tests did not finish within {TIMEOUT_SECONDS} s"
    return completed.returncode == 0, completed.stdout + completed.stderr


def main():
    event = json.load(sys.stdin)
    if not should_run(event):
        return
    project_dir = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or os.getcwd())
    passed, output = run_tests(project_dir)
    if not passed:
        tail = "\n".join(output.strip().splitlines()[-TAIL_LINES:])
        print(f"Unit tests fail after this edit:\n{tail}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

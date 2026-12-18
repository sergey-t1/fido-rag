"""Claude Code PreToolUse hook: keep the agent away from the benchmark and from heavy runs.

Reads the hook event (JSON) on stdin. Exit code 2 blocks the tool call and shows the
reason on stderr to Claude; exit code 0 lets the normal permission flow continue.
"""

import json
import os
from pathlib import Path
import re
import sys

PROTECTED_FILES = {
    "generation_golden_set.json": (
        "generation_golden_set.json is the benchmark; changing it to fit the answers would make "
        "every score meaningless. If the user explicitly asked for this change, tell them this "
        "hook blocks it and let them edit the file themselves."
    ),
    ".env": "Secrets are not edited by the agent.",
}
PROTECTED_DIRS = {
    "storage": "storage/ is the generated index; rebuild it with `python build_index.py`.",
    "logs": "logs/ holds query traces written by the app.",
    "eval_results": "eval_results/ holds evaluation run records; produce them by running the evaluation.",
}
HEAVY_RUN = re.compile(r"\bpython[\d.]*\s+(?:-\S+\s+)*(?:\S*/)?evaluate_generation(?:\.py)?\b")
HEAVY_RUN_REASON = (
    "evaluate_generation.py runs the local LLM and judge over 33 cases for many minutes and "
    "heats the user's laptop. Give the user the exact command and ask them to run it."
)
FILE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}


def _edited_path(tool_input):
    return tool_input.get("file_path") or tool_input.get("notebook_path") or tool_input.get("path")


def check(event, project_dir):
    """Return the reason to block this tool call, or None to allow it."""
    tool = event.get("tool_name")
    tool_input = event.get("tool_input") or {}

    if tool == "Bash":
        command = tool_input.get("command") or ""
        if HEAVY_RUN.search(command) and "--help" not in command:
            return HEAVY_RUN_REASON
        return None

    if tool in FILE_TOOLS:
        raw = _edited_path(tool_input)
        if not raw:
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = Path(event.get("cwd") or project_dir) / path
        try:
            relative = path.resolve().relative_to(Path(project_dir).resolve())
        except ValueError:
            return None  # outside the repository: not this hook's business
        if len(relative.parts) == 1 and relative.name in PROTECTED_FILES:
            return PROTECTED_FILES[relative.name]
        if relative.parts and relative.parts[0] in PROTECTED_DIRS:
            return PROTECTED_DIRS[relative.parts[0]]
    return None


def main():
    event = json.load(sys.stdin)
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or os.getcwd()
    reason = check(event, project_dir)
    if reason:
        print(f"Blocked by .claude/hooks/guard.py: {reason}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

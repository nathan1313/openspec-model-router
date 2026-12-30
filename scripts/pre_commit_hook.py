#!/usr/bin/env python3
"""Git pre-commit hook for openspec-model-router.

Blocks the commit if either:
  - data/model_benchmarks.yaml fails schema validation
  - config.yaml fails schema validation
  - The two YAMLs drift (model missing from one, tier mismatch)
  - pytest fails

Bypass in emergencies: git commit --no-verify

To install (one-time, after clone):
  python scripts/install_hooks.py
"""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]  # scripts/pre_commit_hook.py → REPO_ROOT
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"


def run(label: str, cmd: list[str]) -> bool:
    print(f"→ {label}: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    return result.returncode == 0


def main() -> int:
    print("=" * 60)
    print("pre-commit hook: validate YAMLs + run tests")
    print("=" * 60)

    # 1. YAML validation (schema + cross-file consistency)
    if not run("validate.py",
                [str(VENV_PYTHON), "scripts/validate.py"]):
        print()
        print("❌ validate.py failed. Fix the issues above or run:")
        print("   git commit --no-verify   # to bypass in emergencies")
        return 1

    # 2. pytest (only run if validate.py passed)
    if not run("pytest", [str(VENV_PYTHON), "-m", "pytest", "-q"]):
        print()
        print("❌ pytest failed. Fix the failing tests or run:")
        print("   git commit --no-verify   # to bypass in emergencies")
        return 1

    print()
    print("✓ pre-commit passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

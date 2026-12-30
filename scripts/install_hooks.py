#!/usr/bin/env python3
"""Install the openspec-model-router git pre-commit hook.

After cloning the repo, run this once to wire the validation+tests
hook into git. Idempotent — safe to re-run.

Usage:
    python scripts/install_hooks.py

What it does:
- Symlinks .git/hooks/pre-commit → scripts/pre_commit_hook.py
- Skips if the hook is already present and points at our script.
- Warns if there's an existing pre-commit hook from elsewhere.
"""
from __future__ import annotations
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_TARGET = REPO_ROOT / ".git" / "hooks" / "pre-commit"
HOOK_SOURCE = REPO_ROOT / "scripts" / "pre_commit_hook.py"


def main() -> int:
    if not HOOK_SOURCE.exists():
        print(f"❌ Missing {HOOK_SOURCE} — repo is incomplete.")
        return 1

    if HOOK_TARGET.is_symlink():
        # Check it points at our script
        existing = HOOK_TARGET.resolve()
        if existing == HOOK_SOURCE.resolve():
            print(f"✓ {HOOK_TARGET} already installed (symlink → {HOOK_SOURCE})")
            return 0
        else:
            print(f"⚠️  {HOOK_TARGET} exists but points at {existing}")
            print(f"   (we wanted {HOOK_SOURCE})")
            print("   Refusing to clobber an existing hook. Run:")
            print(f"     rm {HOOK_TARGET}")
            print("   then re-run this script.")
            return 1

    if HOOK_TARGET.exists():
        print(f"⚠️  {HOOK_TARGET} exists as a regular file.")
        print("   Not clobbering. To install our hook:")
        print(f"     rm {HOOK_TARGET}")
        print("   then re-run this script, or copy manually:")
        print(f"     cp {HOOK_SOURCE} {HOOK_TARGET} && chmod +x {HOOK_TARGET}")
        return 1

    # Make the script executable
    HOOK_SOURCE.chmod(0o755)
    # Symlink
    HOOK_TARGET.symlink_to(HOOK_SOURCE)
    print(f"✓ Installed {HOOK_TARGET} → {HOOK_SOURCE}")
    print()
    print("  Now every 'git commit' will run validate.py + pytest first.")
    print("  To bypass: git commit --no-verify")
    return 0


if __name__ == "__main__":
    sys.exit(main())

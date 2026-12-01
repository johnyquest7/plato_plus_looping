"""Safe helper to commit and push lightweight experiment results from Colab back to GitHub.

Enforces strict public-repo & zero-PII hygiene:
- Runs privacy_guard across all candidate files before staging/committing
- Stages only lightweight files under results/ (<= 10 MB, no binaries/weights)
- Uses anonymized git author metadata
- Uses GITHUB_TOKEN ephemerally during push and immediately scrubs remote URL
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

from plato_loop.privacy_guard import assert_clean_repo

DEFAULT_REPO = "johnyquest7/plato_plus_looping"
DEFAULT_GIT_USER = "plato-loop-research"
DEFAULT_GIT_EMAIL = "research@users.noreply.github.com"


def _run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=check,
        capture_output=True,
        text=True,
    )


def push_results_to_github(
    repo_dir: str | Path = ".",
    results_subdir: str = "results",
    commit_message: str = "Add experiment results",
    *,
    github_repo: str = DEFAULT_REPO,
    github_token: Optional[str] = None,
    branch: str = "main",
    git_user_name: str = DEFAULT_GIT_USER,
    git_user_email: str = DEFAULT_GIT_EMAIL,
    max_file_mb: float = 10.0,
) -> dict:
    """Validate privacy & sizes, commit, rebase, and push lightweight results/ to GitHub."""
    root = Path(repo_dir).resolve()
    res_path = (root / results_subdir).resolve()
    if not res_path.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_subdir}")

    # Enforce zero-PII and binary/size guard before staging anything
    assert_clean_repo(res_path, max_file_mb=max_file_mb, include_runtime_identities=True)

    token = github_token or os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError(
            "GITHUB_TOKEN not provided. Add GITHUB_TOKEN to Colab Secrets or pass github_token=..."
        )

    _run_git(["config", "user.name", git_user_name], cwd=root)
    _run_git(["config", "user.email", git_user_email], cwd=root)
    _run_git(["add", results_subdir], cwd=root)

    status = _run_git(["status", "--porcelain", results_subdir], cwd=root).stdout.strip()
    if not status:
        print("[git_sync] No new changes under results/ to commit.")
        return {"pushed": False, "reason": "no_changes"}

    _run_git(["commit", "-m", commit_message], cwd=root)

    clean_url = f"https://github.com/{github_repo}.git"
    auth_url = f"https://x-access-token:{token}@github.com/{github_repo}.git"
    try:
        _run_git(["remote", "set-url", "origin", auth_url], cwd=root)
        _run_git(["pull", "--rebase", "origin", branch], cwd=root, check=False)
        _run_git(["push", "origin", branch], cwd=root, check=True)
    finally:
        _run_git(["remote", "set-url", "origin", clean_url], cwd=root, check=False)

    print(f"[git_sync] Pushed {results_subdir}/ to https://github.com/{github_repo} ({branch})")
    return {"pushed": True, "commit_message": commit_message}

"""Automated zero-PII, path, secret, and binary-artifact scanner for public repo hygiene.

Run before any commit or push (automatically invoked by git_sync.py):
    python -m plato_loop.privacy_guard .
"""

from __future__ import annotations

import os
import re
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

FORBIDDEN_SUFFIXES = {
    ".pt", ".pth", ".bin", ".safetensors", ".gguf", ".ckpt",
    ".npz", ".npy", ".parquet", ".env", ".key", ".pem",
}

SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
    ".venv", "venv", "artifacts", "checkpoints", "cache", "hf_cache", "work",
}

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".yaml", ".yml",
    ".csv", ".ipynb", ".cfg", ".ini", ".sh", ".gitignore",
}

# Universal static patterns that should NEVER appear in the public repository.
STATIC_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("windows_drive_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\](?:Users|Documents|Program|Windows|OneDrive)", re.IGNORECASE)),
    ("windows_backslash_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\[A-Za-z0-9_ .-]+\\")),
    ("unix_home_path", re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+")),
    ("cloud_drive_path", re.compile(r"/content/drive/|MyDrive|Shared\s+drives|OneDrive|Dropbox|iCloud", re.IGNORECASE)),
    ("secret_token", re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{20,})\b")),
    ("personal_email", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b|example\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]

# Files that define the scanner patterns themselves are exempted from self-matching pattern strings.
SELF_EXEMPT_FILENAMES = {"privacy_guard.py", "test_core.py"}


@dataclass(frozen=True)
class PrivacyViolation:
    path: str
    rule: str
    detail: str


def _collect_runtime_identities() -> list[tuple[str, str]]:
    """Collect active OS username & hostname dynamically (never hardcoded) to block leaks."""
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    candidates = [
        ("env_username", os.environ.get("USERNAME", "")),
        ("env_user", os.environ.get("USER", "")),
        ("env_computername", os.environ.get("COMPUTERNAME", "")),
    ]
    try:
        candidates.append(("hostname", socket.gethostname()))
    except Exception:
        pass

    generic_names = {"root", "user", "colab", "runner", "codespace", "admin", "ubuntu", "localhost"}
    for label, val in candidates:
        cleaned = val.strip()
        low = cleaned.lower()
        if len(cleaned) >= 4 and low not in generic_names and low not in seen:
            seen.add(low)
            items.append((label, cleaned))
    return items


def scan_text(
    text: str,
    rel_path: str,
    *,
    runtime_identities: Sequence[tuple[str, str]] = (),
    check_static_patterns: bool = True,
) -> list[PrivacyViolation]:
    """Scan a text blob for forbidden paths, secrets, emails, or runtime host/user identifiers."""
    violations: list[PrivacyViolation] = []
    if check_static_patterns:
        for rule_name, pattern in STATIC_FORBIDDEN_PATTERNS:
            m = pattern.search(text)
            if m:
                snippet = m.group(0)[:60]
                violations.append(
                    PrivacyViolation(
                        path=rel_path,
                        rule=rule_name,
                        detail=f"Matched forbidden pattern ({rule_name}): {snippet!r}",
                    )
                )

    text_low = text.lower()
    for label, ident in runtime_identities:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(ident.lower())}(?![A-Za-z0-9])", text_low):
            violations.append(
                PrivacyViolation(
                    path=rel_path,
                    rule=f"runtime_identity_{label}",
                    detail=f"Matched local runtime identifier ({label})",
                )
            )
    return violations


def scan_directory(
    root_dir: str | Path,
    *,
    max_file_mb: float = 10.0,
    include_runtime_identities: bool = True,
    paths: Optional[Iterable[Path]] = None,
) -> list[PrivacyViolation]:
    """Scan all tracked/candidate files under root_dir for PII, secrets, or forbidden binaries."""
    root = Path(root_dir).resolve()
    max_bytes = int(max_file_mb * 1024 * 1024)
    runtime_ids = _collect_runtime_identities() if include_runtime_identities else []
    violations: list[PrivacyViolation] = []

    if paths is None:
        candidate_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                candidate_files.append(Path(dirpath) / fn)
    else:
        candidate_files = [Path(p).resolve() for p in paths if Path(p).is_file()]

    for file_path in candidate_files:
        try:
            rel = str(file_path.relative_to(root)).replace("\\", "/")
        except ValueError:
            rel = file_path.name

        if file_path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(
                PrivacyViolation(
                    path=rel,
                    rule="forbidden_suffix",
                    detail=f"Forbidden binary/secret file suffix: {file_path.suffix}",
                )
            )
            continue

        size = file_path.stat().st_size
        if size > max_bytes:
            violations.append(
                PrivacyViolation(
                    path=rel,
                    rule="oversized_file",
                    detail=f"File size {size / (1024 * 1024):.2f} MB exceeds limit {max_file_mb} MB",
                )
            )

        is_text = (file_path.suffix.lower() in TEXT_SUFFIXES) or (file_path.name in TEXT_SUFFIXES)
        if not is_text:
            continue

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        exempt_static = file_path.name in SELF_EXEMPT_FILENAMES
        violations.extend(
            scan_text(
                content,
                rel,
                runtime_identities=runtime_ids,
                check_static_patterns=not exempt_static,
            )
        )

    return violations


def assert_clean_repo(
    root_dir: str | Path,
    *,
    max_file_mb: float = 10.0,
    include_runtime_identities: bool = True,
    paths: Optional[Iterable[Path]] = None,
) -> None:
    """Raise ValueError if any privacy/hygiene violations exist."""
    violations = scan_directory(
        root_dir,
        max_file_mb=max_file_mb,
        include_runtime_identities=include_runtime_identities,
        paths=paths,
    )
    if violations:
        lines = [f"Privacy guard blocked operation ({len(violations)} violation(s)):"]
        for v in violations[:25]:
            lines.append(f"  - [{v.rule}] {v.path}: {v.detail}")
        raise ValueError("\n".join(lines))


def main(argv: Sequence[str] | None = None) -> int:
    target = Path(argv[0]) if argv else Path(".")
    try:
        assert_clean_repo(target)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"[privacy_guard] PASS: No PII, local paths, secrets, or forbidden binaries detected in {target.resolve().name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

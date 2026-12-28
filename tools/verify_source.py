"""Validate the source tree against the shipped inventory (stdlib, no network)."""

from pathlib import Path, PurePosixPath
import hashlib
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    root = root.resolve(strict=True)
    entries = (root / "SOURCE.sha256").read_text("utf-8").splitlines()
    names = set()
    for row in entries:
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", row)
        if not m:
            raise ValueError("Bad manifest line")
        sha, name = m.groups()
        parts = PurePosixPath(name).parts
        path = root.joinpath(*parts)
        if (
            not parts
            or "\\" in name
            or ":" in name
            or ".." in parts
            or name.casefold() in names
            or not path.resolve(strict=True).is_relative_to(root)
        ):
            raise ValueError("Invalid or duplicated manifest path")
        names.add(name.casefold())
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Source SHA-256 mismatch: {name}")
    required = {
        "build.cmd",
        "prepare.cmd",
        "tools/convert.py",
        "native/small4.cu",
        "tools/preview.json",
        "fidelity/recipe.json",
        "webui/server.py",
        "requirements.txt",
    }
    if not required.issubset(names):
        raise ValueError("Incomplete manifest")
    print(f"Source SHA-256 OK: {len(entries)} files.")


if __name__ == "__main__":
    try:
        verify()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Any

DEFAULT_MAX_OUTPUT_BYTES = 16 * 1024 * 1024 * 1024


def collect_artifacts(output_dir: Path) -> list[dict[str, Any]]:
    if not output_dir.is_dir() or output_dir.is_symlink():
        return []
    base = output_dir.resolve()
    items: list[dict[str, Any]] = []
    for root, dirs, files in os.walk(base, followlinks=False):
        root_path = Path(root)
        dirs[:] = sorted(d for d in dirs if not (root_path / d).is_symlink())
        for filename in sorted(files):
            file_path = root_path / filename
            if file_path.is_symlink() or not file_path.is_file():
                continue
            rel = file_path.relative_to(base).as_posix()
            ctype, _ = mimetypes.guess_type(filename)
            if not ctype and filename.endswith(".log"):
                ctype = "text/plain; charset=utf-8"
            items.append(
                {
                    "name": rel,
                    "size": file_path.stat().st_size,
                    "content_type": ctype or "application/octet-stream",
                }
            )
    items.sort(key=lambda item: item["name"])
    return items

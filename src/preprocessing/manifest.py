"""Read fixed evaluation IDs from archived benchmark records or manifest files."""

import json
from pathlib import Path, PurePosixPath


def build_manifest(records_path: Path) -> list[str]:
    """Return unique image IDs in the original benchmark order."""
    sample_ids: dict[str, None] = {}
    with records_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            filename = record.get("file_name")
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError(f"{records_path}:{line_number}: missing file_name")
            sample_id = PurePosixPath(filename.replace("\\", "/")).stem
            if not sample_id:
                raise ValueError(f"{records_path}:{line_number}: empty sample ID")
            sample_ids.setdefault(sample_id, None)
    return list(sample_ids)


def read_manifest(path: Path) -> list[str]:
    """Read newline-delimited sample IDs from a text manifest file."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    raw: Path
    processed: Path
    marts: Path
    reports: Path

    @classmethod
    def from_root(cls, root: str | Path) -> "ProjectPaths":
        root_path = Path(root).resolve()
        data_path = root_path / "data"
        raw = data_path / "raw"
        processed = data_path / "processed"
        marts = data_path / "marts"
        reports = data_path / "reports"

        for path in (raw, processed, marts, reports):
            path.mkdir(parents=True, exist_ok=True)

        return cls(root=root_path, raw=raw, processed=processed, marts=marts, reports=reports)


@dataclass(frozen=True)
class GenerationConfig:
    n_users: int = 12000
    start_date: str = "2025-01-01"
    end_date: str = "2025-03-31"
    seed: int = 42

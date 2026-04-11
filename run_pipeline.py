from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from campaign_analytics.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end pipeline for marketing campaign analytics project."
    )
    parser.add_argument("--project-root", type=str, default=".", help="Root folder of the repository.")
    parser.add_argument("--n-users", type=int, default=12000, help="Number of synthetic users.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible generation.")
    parser.add_argument("--start-date", type=str, default="2025-01-01", help="Synthetic registration start date.")
    parser.add_argument("--end-date", type=str, default="2025-03-31", help="Synthetic registration end date.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_pipeline(
        project_root=args.project_root,
        n_users=args.n_users,
        seed=args.seed,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nАртефакты сохранены в: {Path(args.project_root).resolve() / 'data'}")


if __name__ == "__main__":
    main()

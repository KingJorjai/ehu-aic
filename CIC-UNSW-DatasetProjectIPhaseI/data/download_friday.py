"""Download CIC-IDS-2017 Friday flows (parquet mirror) into data/friday/.

Mirror: bvsam/cic-ids-2017 on Hugging Face (CSVs converted to parquet,
timestamps normalized to UTC). Only the 3 Friday files are fetched:

- Friday-WorkingHours-Morning (Botnet)
- Friday-WorkingHours-Afternoon-DDos (DDoS)
- Friday-WorkingHours-Afternoon-PortScan (PortScan)

Data stays out of git (see .gitignore). Cite the original paper:
Sharafaldin et al., ICISSP 2018.

Usage:
    .venv/bin/python CIC-UNSW-DatasetProjectIPhaseI/data/download_friday.py
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "bvsam/cic-ids-2017"
BASE = Path(__file__).resolve().parent
DEST = BASE / "friday"

PATTERNS = [
    "machine_learning/Friday-*.parquet",
    "traffic_labels/Friday-*.parquet",
]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        allow_patterns=PATTERNS,
        local_dir=DEST,
    )
    print("Downloaded into:", path)
    for p in sorted(Path(path).rglob("*.parquet")):
        print(f"  {p.relative_to(path)}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Download the official NSL-KDD split (not committed — 27 MB, publicly available).

    python src/fetch_data.py

Every file is verified against its canonical record count, so a truncated download or a
re-hosted variant fails loudly instead of silently changing the results.
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
BASE = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master"

EXPECTED = {
    "KDDTrain+.txt": 125973,
    "KDDTest+.txt": 22544,
    "KDDTest-21.txt": 11850,
    "KDDTrain+_20Percent.txt": 25192,
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    bad = []
    for name, rows in EXPECTED.items():
        dest = RAW / name
        if dest.exists() and sum(1 for _ in dest.open(encoding="utf-8", errors="replace")) == rows:
            print(f"  {name:26s} already present ({rows:,} rows)")
            continue
        url = f"{BASE}/{name.replace('+', '%2B')}"
        print(f"  {name:26s} downloading ...", end="", flush=True)
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            print(f" FAILED ({e})"); bad.append(name); continue
        got = sum(1 for _ in dest.open(encoding="utf-8", errors="replace"))
        cols = len(dest.open(encoding="utf-8").readline().split(","))
        if got != rows:
            print(f" WRONG SIZE: {got:,} rows, expected {rows:,}"); bad.append(name)
        else:
            print(f" ok ({got:,} rows x {cols} cols)")
    if bad:
        sys.exit(f"\nfailed: {', '.join(bad)}")
    print(f"\nall four files verified -> {RAW}")


if __name__ == "__main__":
    main()

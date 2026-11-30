from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_ml1m(out_dir: str | Path = "data/raw") -> Path:
    out_dir = Path(out_dir)
    target = out_dir / "ml-1m"
    if (target / "ratings.dat").exists():
        print(f"Already downloaded: {target}")
        return target
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(out_dir)
    print(f"Saved to {target}")
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw")
    download_ml1m(p.parse_args().out)

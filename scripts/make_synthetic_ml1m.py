import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recsys.data.synthetic import main

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw/ml-1m-synthetic")
    p.add_argument("--users", type=int, default=2000)
    p.add_argument("--items", type=int, default=1500)
    p.add_argument("--mean-len", type=int, default=80)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    main(a.out, a.users, a.items, a.mean_len, a.seed)

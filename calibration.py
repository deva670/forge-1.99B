"""Label-independent application of an order-preserving confidence transform."""

import argparse
import json
import math
import sys
from pathlib import Path


def transform(p, power=1.0, bonus=0.0):
    if (
        not p
        or not all(type(v) in (float, int) and 0 <= v <= 1 for v in p.values())
        or abs(sum(p.values()) - 1) > 1e-5
        or not 0.1 <= power <= 8
        or not 0 <= bonus <= 4
    ):
        raise ValueError("invalid probabilities or calibration parameters")
    if power == 1 and bonus == 0:
        return p.copy()
    peak = max(p.values())
    w = {k: (v / peak) ** power * (math.exp(bonus) if v == peak else 1.0) for k, v in p.items()}
    total = math.fsum(w.values())
    out = {k: v / total for k, v in w.items()}
    if min(p, key=lambda k: (-p[k], k)) != min(out, key=lambda k: (-out[k], k)):
        raise ValueError("floating-point tie changed winner")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument(
        "--policy", default="joint", choices=("joint", "brier", "ece", "square", "raw")
    )
    args = parser.parse_args()
    spec = json.loads(args.lock.read_text())["policies"][args.policy]["parameters"]
    for line in sys.stdin:
        row = json.loads(line)
        row["probs"] = transform(row["probs"], **spec)
        print(json.dumps(row, allow_nan=False))

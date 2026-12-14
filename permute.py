"""One frozen model with deterministic choice order changes and optional same-model averaging."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import prune

STYLES = [
    ("reverse",),
    ("length",),
    ("shuffle",),
    ("original", "reverse"),
    ("original", "reverse", "length", "shuffle"),
]


def reorder(row, style):
    spec = row["question"]
    choices = spec.get("criteria")
    if spec["type"] != "choice" or style == "original":
        return row
    keys = list(choices)
    if style == "reverse":
        keys.reverse()
    elif style == "length":
        keys.sort(key=lambda k: (len(str(choices[k])) if isinstance(choices, dict) else len(k), k))
    elif style == "shuffle":
        keys.sort(key=lambda k: hashlib.sha256(("order4-" + str(k)).encode()).digest())
    else:
        raise ValueError(style)
    return dict(
        row,
        question=dict(
            spec, criteria={k: choices[k] for k in keys} if isinstance(choices, dict) else keys
        ),
    )


def average(call, row, styles):
    forecasts = []
    for style in styles:
        forecasts.append(call(reorder(row, style)))
        if row["question"]["type"] != "choice":
            break
    return dict(
        probs={k: sum(v[k] for v in forecasts) / len(forecasts) for k in forecasts[0]},
        calls=len(forecasts),
    )


def run(a):
    import decision
    import modes
    import torch
    import transformers

    if decision.sha(a.archive) != a.digest:
        raise ValueError("package digest")
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(a.archive) as z:
            if any(n != Path(n).name for n in z.namelist()):
                raise ValueError("expected flat bundle")
            z.extractall(tmp)
        sys.path.insert(0, tmp)
        from serve import Forge

        spec = json.loads((Path(tmp) / "serving.json").read_text())
        size = spec["size"]
        base = Path((prune.CONTROL / f"torchcast{size}.model-path").read_text().strip())
        engine = Forge(base, Path(tmp))
        styles = STYLES[a.i]
        info = dict(
            job=a.out.name,
            gpu=torch.cuda.get_device_name(),
            base=spec["base"],
            size=size,
            torch=torch.__version__,
            transformers=transformers.__version__,
            source=decision.sha(Path(modes.__file__)),
            package=a.digest,
            parent=engine.model,
            style="+".join(styles),
            order=decision.sha(Path(__file__)),
        )
        # Use the raw distribution on each view, then fit a separate lock on the mean.
        modes.profile(a.out, info, lambda r: average(engine.call, r, styles))


if __name__ == "__main__":
    prune.runtime()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("i", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("digest")
    run(p.parse_args())

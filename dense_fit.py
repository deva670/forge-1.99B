"""Full-parameter recovery for the merged Forge decoder, including embedding and readout."""

import gc
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from unittest.mock import patch

import prune

PARENT = Path("outputs/65153346_0/forge-3.31B")
MANIFEST = "bf603844ae388c22f5612d78d47988f62821c4728f792cd4848d1d4887c94ba4"
# learning rate, soft-label fraction, seed, choice permutation
TRIALS = [
    (1.5e-6, 0.45, 73, "reverse"),
    (4e-6, 0.8, 81, "random"),
    (1e-6, 0.0, 17, "random"),
    (6e-6, 0.4, 87, "reverse"),
]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load():
    if sha(PARENT / "SHA256SUMS") != MANIFEST:
        raise ValueError("parent changed")
    sys.path.insert(0, str(PARENT.resolve()))
    from standalone import Forge

    with patch.object(Forge, "_record_graphs", lambda self: None):
        net = Forge()
    if net.graphs:
        raise ValueError("training requires eager execution")
    return net


def factors(g, old, beta):
    """Reconstruct the factored second moment, using update clipping as in Adafactor."""
    import torch

    if g.ndim != 2:
        v = old[0] if old else torch.zeros_like(g)
        v.mul_(beta).addcmul_(g, g, value=1 - beta)
        g.mul_(v.clamp_min(1e-30).rsqrt())
        return (v,)
    r, c = old or (g.new_zeros(g.size(0)), g.new_zeros(g.size(1)))
    r.lerp_(torch.linalg.vector_norm(g, dim=1).square().div_(g.size(1)), 1 - beta)
    c.lerp_(torch.linalg.vector_norm(g, dim=0).square().div_(g.size(0)), 1 - beta)
    g.mul_((r / r.mean().clamp_min(1e-30)).clamp_min(1e-30).rsqrt()[:, None])
    g.mul_(c.clamp_min(1e-30).rsqrt()[None, :])
    return r, c


def update(params, master, states, step, lr, n):
    import torch

    beta = 1 - step ** (-0.8)
    errors = []
    for k, p in params.items():
        if p.grad is None:
            raise ValueError(("unused weight", k))
        g = p.grad.detach().float().div_(n)
        p.grad = None
        states[k] = factors(g, states.get(k), beta)
        rms = torch.linalg.vector_norm(g) / math.sqrt(g.numel())
        errors.append(rms)
        master[k].add_(g.mul_(rms.clamp_min(1).reciprocal()), alpha=-lr)
        p.copy_(master[k])
        del g
    if not torch.isfinite(torch.stack(errors)).all():
        raise ValueError("nonfinite update")


def panels(net, mass, seed, order, limit, maximum=640):
    import decision
    import distill
    import recover
    from permute import reorder

    rng = random.Random(seed)
    doc = Path("data/data.json")
    if sha(doc) != "b3395fce149db168f596911cf5e361119bc659d77acc72eda7705eac12a61b5f":
        raise ValueError("manifest")

    def split(key):
        f = doc.with_name(key + ".jsonl")
        if sha(f) != json.loads(doc.read_text())[key]["digest"]:
            raise ValueError("data")
        return decision.read(f)

    train = split("train")
    soft, teacher = distill.read_teacher(train, [Path(f"outputs/65150272_{i}") for i in range(4)])
    train = distill.combine(train, soft, mass)
    rng.shuffle(train)

    def prepare(rows, how, budget):
        samples = []
        for r in rows:
            if how == "random" and r["question"]["type"] == "choice":
                q = r["question"]
                c = q["criteria"]
                keys = list(c)
                rng.shuffle(keys)
                r = dict(
                    r,
                    question=dict(
                        q, criteria={k: c[k] for k in keys} if isinstance(c, dict) else keys
                    ),
                )
            else:
                r = reorder(r, "reverse")
            item = recover.encode(net, r, "4")
            if len(item["ids"]) <= maximum:
                samples.append(item)
                if len(samples) == budget:
                    break
        return samples

    samples = prepare(train, order, limit)
    dev = prepare(split("dev"), "reverse", 256)
    if (
        len(samples) != limit
        or len(dev) < 120
        or {x["id"] for x in samples} & {x["id"] for x in dev}
    ):
        raise ValueError("coverage")
    return samples, dev, teacher


def validate(net, dev):
    import decision
    import recover
    import torch

    outputs = []
    with torch.no_grad():
        for batch in decision.batches(dev, 1280):
            z = recover.forward(net, batch, "4").tolist()
            outputs.extend((r, v[: len(r["keys"])]) for r, v in zip(batch, z, strict=True))
    result = decision.calibrate(outputs)
    scores = []
    errors = [0.0] * 10
    for r, z in outputs:
        p = decision.distribution(z, result["temperature"][r["kind"]])
        y = r["target"]
        scores.append(sum((x - t) ** 2 for x, t in zip(p, y, strict=True)))
        errors[min(9, int(max(p) * 10))] += max(p) - (p.index(max(p)) == y.index(max(y)))
    b = sum(scores) / len(outputs)
    e = sum(map(abs, errors)) / len(outputs)
    result.update(
        brier=b,
        ece=e,
        objective=b
        + 0.35 * e
        + 1
        - result["dev_correct"] / len(outputs)
        + 0.025 * result["dev_loss"],
    )
    return result


def train(net, samples, dev, lr, seed, out, interval):
    import decision
    import recover
    import torch
    import tune

    rng = random.Random(seed)
    net.body.requires_grad_(True)
    net.letter_rows = net.letter_rows.detach().requires_grad_(True)
    params = dict(net.body.named_parameters(), readout=net.letter_rows)
    master = {k: p.detach().to(dtype=torch.float32, copy=True) for k, p in params.items()}
    states = {}
    count = sum(p.numel() for p in params.values())
    print("trainable", count, "dev", len(dev), flush=True)
    history = [dict(examples=0, **validate(net, dev))]
    print(history[-1], flush=True)
    best = None
    step = 0
    for start in range(0, len(samples), interval):
        batches = list(decision.batches(samples[start : start + interval], 768))
        rng.shuffle(batches)
        pending = 0
        for j, batch in enumerate(batches):
            loss = tune.objective(recover.forward(net, batch, "4"), batch, "joint")
            (loss * len(batch)).backward()
            pending += len(batch)
            if pending >= 16 or j == len(batches) - 1:
                step += 1
                rate = lr * min(1.0, step / 4) * (1 - 0.8 * start / len(samples))
                with torch.no_grad():
                    update(params, master, states, step, rate, pending)
                pending = 0
                if step == 1 or step % 16 == 0:
                    print(
                        "step",
                        step,
                        round(loss.item(), 5),
                        torch.cuda.max_memory_allocated() / 2**30,
                        flush=True,
                    )
        result = dict(examples=min(start + interval, len(samples)), **validate(net, dev))
        history.append(result)
        print(result, flush=True)
        (out / "history.json").write_text(json.dumps(history))
        # Compare all trained checkpoints to the frozen baseline separately.
        if best is None or result["objective"] < best["objective"]:
            best = result
            snapshot = {k: v.detach().cpu() for k, v in params.items()}
    del states, master
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(snapshot[k])
            p.requires_grad_(False)
    restored = validate(net, dev)
    if abs(restored["objective"] - best["objective"]) > 1e-5:
        raise ValueError("restore")
    return dict(trainable=count, history=history, chosen=best, steps=step, restored=restored)


def finish(net, out, info, save_model=True):
    import modes
    import torch
    from safetensors.torch import save_file

    if save_model:
        net.body.save_pretrained(out / "decoder", max_shard_size="8GB")
        save_file({"readout": net.letter_rows.contiguous()}, str(out / "readout.safetensors"))
        info["weights"] = {
            str(f.relative_to(out)): sha(f)
            for f in [*sorted((out / "decoder").glob("*")), out / "readout.safetensors"]
            if f.is_file()
        }
    gc.collect()
    torch.cuda.empty_cache()
    net._record_graphs()
    info.update(graphs=len(net.graphs), gpu=torch.cuda.get_device_name(), job=out.name)
    modes.profile(out, info, lambda r: dict(probs=net.predict(r)))


def run(i, out):
    import torch

    lr, mass, seed, order = TRIALS[i]
    torch.manual_seed(seed)
    net = load()
    samples, dev, teacher = panels(net, mass, seed, order, 1024)
    info = dict(arm=TRIALS[i], teacher=teacher, worker=sha(Path(__file__)), parent=MANIFEST)
    info.update(train(net, samples, dev, lr, seed, out, 256))
    finish(net, out, info)


if __name__ == "__main__":
    prune.runtime()
    run(int(sys.argv[1]), Path(sys.argv[2]))

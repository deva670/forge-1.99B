"""Structured decoder pruning on the pinned Torchcast releases. Text inference only."""

import argparse
import os
import sys
from pathlib import Path

CONTROL = Path(os.environ.get("FORGE_CONTROL", "control"))  # build-time only; not used at inference
KERNEL = os.environ.get("FORGE_KERNEL", sys.executable)  # build-time only
REVISIONS = {
    "4": "492bfb19662f3c6e601cc9c4bd2911ac95609ed4",
    "31": "9f59dd971a096d7082690a5cda5aa63561473fc9",
}


def runtime():
    if sys.executable != KERNEL:
        os.environ.update(
            PYTHONPATH=os.pathsep.join(
                [str(Path.cwd()), str(CONTROL / "graph-deps.VtDkwjxL"), str(CONTROL)]
            ),
            TC_ALLOW_SLOW="1",
            TC_GRAPHS="0",
            TC_SLIDE="sdpa",
        )
        os.execv(KERNEL, [KERNEL, *sys.argv])


def load(size):
    import decision
    import modes
    import torch
    import transformers
    from run import Specialist

    path = Path((CONTROL / f"torchcast{size}.model-path").read_text().strip())
    if path.name != REVISIONS[size] or torch.cuda.device_count() != 1:
        raise ValueError("wrong snapshot or allocation")
    torch.backends.cuda.enable_cudnn_sdp(False)
    handle = Specialist(path, "torchcast4" if size == "4" else "torchcast31-nf4")
    net = handle.model
    net.body.requires_grad_(False)
    info = dict(
        job=os.environ["SLURM_ARRAY_JOB_ID"] + "_" + os.environ["SLURM_ARRAY_TASK_ID"],
        size=size,
        base=path.name,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        source=decision.sha(Path(modes.__file__)),
        loader=decision.sha(CONTROL / "run.py"),
        pruning=decision.sha(Path(__file__)),
        config=decision.sha(path / "decision_config.json"),
        implementation=decision.sha(path / "torchcast_decision/model.py"),
    )
    if size == "4":
        from batch import fused_dispatch

        info["dispatch"] = fused_dispatch()
    else:
        info["compression"] = handle.compression
    return handle, info


def rank(handle):
    """Estimate relative block change at real tokens on training examples only."""
    import decision
    import torch
    from torch.nn.functional import cosine_similarity

    data = Path("data/train.jsonl")
    if decision.sha(data) != "15caa7cda4e7fd61233c77cb48e0afaf7a326c52dab202830677d7a95a20d3ed":
        raise ValueError("unexpected training sample")
    layers = handle.model.body.layers
    scores = [[] for _ in layers]

    def hook(i):
        def measure(module, args, out):
            before = args[0][0].float()
            after = out[0].float()
            scores[i].append(1 - cosine_similarity(before, after, dim=-1))

        return measure

    hooks = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    try:
        for r in decision.read(data)[:32]:
            _, usage = handle.model.decide(r["state"], {"x": r["question"]})
            n = usage["input_tokens"]
            for seq in scores:
                if n > len(seq[-1]):
                    raise ValueError("multi-pass training sample")
                seq[-1] = seq[-1][:n].mean()
    finally:
        for h in hooks:
            h.remove()
    return [float(torch.stack(x).mean()) for x in scores]


def cut(body, indices):
    import torch

    keep = [i for i in range(len(body.layers)) if i not in indices]
    if len(body.layers) - len(keep) != len(indices) or not keep:
        raise ValueError("invalid layer removal")
    body.layers = torch.nn.ModuleList(body.layers[i] for i in keep)
    body.config.layer_types = [body.config.layer_types[i] for i in keep]
    body.config.num_hidden_layers = len(keep)


def graphs(handle, info):
    import torch
    from torchcast_decision import model as impl

    net = handle.model
    torch.cuda.empty_cache()
    if info["size"] == "4":
        impl.GRAPH_MAX_ROWS = 1
        impl.GRAPH_LONGEST = 4096
        net._record_graphs()
    else:
        for n in range(1024, 0, -64):
            net._capture(n)
    info["graphs"] = sorted(map(str, net.graphs))
    info["resident_gib"] = torch.cuda.memory_allocated() / 2**30


def run(a):
    import modes
    import torch

    handle, info = load(a.size)
    body = handle.model.body
    count = a.counts[a.i]
    with torch.no_grad():
        scores = rank(handle)
        # Preserve the input and output endpoints.
        indices = sorted(range(2, len(scores) - 2), key=scores.__getitem__)[:count]
        if len(indices) != count:
            raise ValueError(count)
        info.update(scores=scores, removed=indices, before=len(scores))
        print("removing", indices, flush=True)
        cut(body, indices)
        graphs(handle, info)
        print("resident", info["resident_gib"], flush=True)
        modes.profile(a.out, info, lambda r: dict(probs=handle.predict(r)))


if __name__ == "__main__":
    runtime()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("i", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("size", choices=REVISIONS)
    p.add_argument("counts", type=int, nargs="+")
    run(p.parse_args())

"""One-pass, typed decision students with a BF16 backbone and low-rank supervised updates."""

import argparse
import json
import random
from pathlib import Path

import prune

CAPS = [100_000_000, 500_000_000, 1_000_000_000, 1_000_000_000]
# Base, teacher fraction, step size, prompt style, examples, rank
ARMS = [(i, 0.45, 7e-5 if i != 3 else 3e-5, "menu", 2048, 8) for i in range(4)]
ARMS += [(i, 0.0, 1.6e-4 if i != 3 else 6e-5, "question", 3072, 16) for i in range(4)]


class Student:
    def __init__(self, base, arm):
        import decision
        import torch
        import transformers

        self.i, _, _, self.style, _, self.rank = arm
        self.t5 = self.i != 3
        if self.t5:
            self.tok = transformers.AutoTokenizer.from_pretrained(base)
            self.net = transformers.AutoModelForSeq2SeqLM.from_pretrained(
                base, dtype=torch.bfloat16, device_map={"": 0}
            ).eval()
            codes = [self.tok.encode(c, add_special_tokens=False) for c in decision.LETTERS]
            if any(len(x) != 1 for x in codes):
                raise ValueError(("non-atomic option", codes))
            self.letters = torch.tensor([x[0] for x in codes], device="cuda")
        else:
            self.tok, self.net, self.head, self.cap = decision.load_base(base, False)
        self.net.requires_grad_(False)
        self.size = sum(p.numel() for p in self.net.parameters()) + (
            0 if self.t5 else self.head.numel()
        )
        if self.size >= CAPS[self.i] or any(
            p.dtype not in (torch.float32, torch.bfloat16) for p in self.net.parameters()
        ):
            raise ValueError("student size or precision")
        self.graphs = {}

    def attach(self):
        import decision
        import torch

        if self.t5:
            for name, layer in list(self.net.named_modules()):
                if name.split(".")[-1] in {"q", "v", "o", "wi_0"} and isinstance(
                    layer, torch.nn.Linear
                ):
                    path, attr = name.rsplit(".", 1)
                    setattr(self.net.get_submodule(path), attr, decision.Residual(layer, self.rank))
            return {k: v for k, v in self.net.named_parameters() if v.requires_grad}
        return decision.attach(self.net, 12, self.rank)

    def merge(self):
        import decision
        import torch

        with torch.no_grad():
            for name, m in list(self.net.named_modules()):
                if isinstance(m, decision.Residual):
                    m.base.weight.copy_(m.base.weight.float() + m.scale * (m.b @ m.a))
                    path, attr = name.rsplit(".", 1)
                    setattr(self.net.get_submodule(path), attr, m.base)
        self.net.requires_grad_(False).eval()

    def encode(self, r):
        import decision

        q = r["question"]
        options = decision.options(q)
        keys = [k for k, _ in options]
        if not 2 <= len(keys) <= len(decision.LETTERS):
            raise ValueError("menu")
        text = (
            r["state"]
            if isinstance(r["state"], str)
            else json.dumps(r["state"], ensure_ascii=False)
        )
        choices = []
        for i, (k, v) in enumerate(options):
            label = str(v or k).strip()
            if q["type"] == "choice" and k.lower() != label.lower():
                label = f"{k}: {label}"
            choices.append(f"({decision.LETTERS[i]}) {label}")
        instruction = q["instructions"]
        menu = "\n".join(choices)
        if self.style == "menu":
            text = f"{text}\n\n{instruction}\nOPTIONS:\n{menu}\nAnswer:"
        else:
            text = f"Question: {instruction}\nContext: {text}\n{instruction}\n{menu}\nAnswer with the letter only:"
        if not self.t5:
            text = (
                self.tok.apply_chat_template(
                    [dict(role="user", content=text)],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                + "("
            )
        ids = self.tok.encode(text, add_special_tokens=self.t5)
        if len(ids) > 4096:
            ids = ids[:2048] + ids[-2048:]
        return dict(
            ids=ids,
            keys=keys,
            kind=q["type"],
            target=[r["target"][k] for k in keys] if "target" in r else None,
        )

    def logits(self, ids, lengths):
        import torch

        if self.t5:
            mask = (
                torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
            ).long()
            start = torch.zeros((ids.shape[0], 1), device=ids.device, dtype=torch.long)
            return (
                self.net(
                    input_ids=ids, attention_mask=mask, decoder_input_ids=start, use_cache=False
                )
                .logits[:, 0]
                .index_select(1, self.letters)
                .float()
            )
        h = self.net(input_ids=ids, use_cache=False).last_hidden_state
        z = h[torch.arange(len(ids), device=ids.device), lengths - 1].float() @ self.head.T
        return self.cap * torch.tanh(z / self.cap) if self.cap else z

    def batch(self, rows):
        import torch

        n = max(len(r["ids"]) for r in rows)
        ids = torch.tensor([r["ids"] + [0] * (n - len(r["ids"])) for r in rows], device="cuda")
        lens = torch.tensor([len(r["ids"]) for r in rows], device="cuda")
        return self.logits(ids, lens)

    def capture(self):
        import torch

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            pool = torch.cuda.graph_pool_handle()
            for n in (2048, 1536, 1024, 768, 512, 384, 256, 192, 128):
                ids = torch.ones((1, n), device="cuda", dtype=torch.long)
                length = torch.tensor([n], device="cuda")
                for _ in range(2):
                    self.logits(ids, length)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=stream):
                    z = self.logits(ids, length)
                self.graphs[n] = (ids, length, g, z)
        torch.cuda.current_stream().wait_stream(stream)

    def predict(self, row, temp):
        import decision
        import torch

        r = self.encode(row)
        n = len(r["ids"])
        width = min((w for w in self.graphs if w >= n), default=None)
        with torch.no_grad():
            if width:
                ids, length, g, z = self.graphs[width]
                ids.copy_(torch.tensor([r["ids"] + [0] * (width - n)]))
                length.fill_(n)
                g.replay()
            else:
                z = self.batch([r])
            p = decision.distribution(z[0, : len(r["keys"])].tolist(), temp[r["kind"]])
        return dict(probs=dict(zip(r["keys"], p, strict=True)), tokens=n)


def run(a):
    import decision
    import distill
    import modes
    import torch
    import transformers
    import tune
    from safetensors.torch import load_file, save_file

    torch.manual_seed(47)
    torch.backends.cuda.enable_cudnn_sdp(False)
    rng = random.Random(47)
    arm = ARMS[a.i]
    idx, mass, rate, _, limit, _ = arm
    manifest = Path("small.json")
    spec = json.loads(manifest.read_text())[idx]
    base = Path(Path(f"small-{idx}.model-path").read_text().strip())
    if base.name != spec["revision"] or any(
        decision.sha(base / f) != digest for f, digest in spec["files"].items()
    ):
        raise ValueError("wrong base")
    engine = Student(base, arm)
    print("loaded", spec["repo"], engine.size, flush=True)
    data = Path("data/data.json")

    def split(name):
        src = data.with_name(name + ".jsonl")
        if decision.sha(src) != json.loads(data.read_text())[name]["digest"]:
            raise ValueError("data mismatch")
        return decision.read(src)

    train = split("train")
    soft, hashes = distill.read_teacher(
        train, [Path("outputs") / f"65150272_{j}" for j in range(4)]
    )
    train = distill.combine(train, soft, mass)
    rng.shuffle(train)

    def short(rows, n):
        out = []
        for r in rows:
            x = engine.encode(r)
            if len(x["ids"]) <= 768:
                out.append(x)
                if len(out) == n:
                    break
        return out

    train = short(train, limit)
    dev = short(split("dev"), 256)
    if len(train) != limit:
        raise ValueError("insufficient training coverage")
    params = engine.attach()
    if not params:
        raise ValueError("no parameters")
    opt = torch.optim.AdamW(list(params.values()), lr=rate, weight_decay=0.01)
    file = a.out / "adapter.safetensors"
    info = dict(
        job=a.out.name,
        arm=arm,
        worker=decision.sha(Path(__file__)),
        data=decision.sha(data),
        manifest=decision.sha(manifest),
        base=spec["revision"],
        repo=spec["repo"],
        teacher=hashes,
        parameters=engine.size,
        trainable=sum(p.numel() for p in params.values()),
        history=[],
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        precision="BF16",
        helpers={
            p: decision.sha(Path(p + ".py")) for p in ("decision", "modes", "distill", "tune")
        },
    )

    @torch.no_grad()
    def validate():
        outputs = []
        for batch in decision.batches(dev, 2048):
            z = engine.batch(batch).tolist()
            outputs.extend((r, v[: len(r["keys"])]) for r, v in zip(batch, z, strict=True))
        stats = decision.calibrate(outputs)
        scores = []
        for r, z in outputs:
            p = decision.distribution(z, stats["temperature"][r["kind"]])
            scores.append(sum((x - y) ** 2 for x, y in zip(p, r["target"], strict=True)))
        stats["objective"] = (
            1
            - stats["dev_correct"] / len(dev)
            + sum(scores) / len(scores)
            + 0.1 * stats["dev_loss"]
        )
        return stats

    for n in range(0, limit + 1, 1024):
        if n:
            batches = list(decision.batches(train[n - 1024 : n], 2048))
            rng.shuffle(batches)
            pending = 0
            for j, b in enumerate(batches):
                loss = tune.objective(engine.batch(b), b, "joint")
                (loss * len(b)).backward()
                pending += len(b)
                if pending >= 12 or j + 1 == len(batches):
                    for v in params.values():
                        if v.grad is not None:
                            v.grad.div_(pending)
                    torch.nn.utils.clip_grad_norm_(
                        list(params.values()), 1, error_if_nonfinite=True
                    )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    pending = 0
        stats = dict(examples=n, **validate())
        info["history"].append(stats)
        print(stats, flush=True)
        # Always ship a trained checkpoint. Record the untouched control separately.
        if n and ("chosen" not in info or stats["objective"] < info["chosen"]["objective"]):
            info["chosen"] = stats
            save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, str(file))
    with torch.no_grad():
        for k, v in load_file(str(file)).items():
            params[k].copy_(v)
        info["weights"] = decision.sha(file)
        info["restored"] = validate()
        if abs(info["restored"]["objective"] - info["chosen"]["objective"]) > 1e-5:
            raise ValueError("reload")
        engine.merge()
        engine.capture()
        info["graphs"] = list(engine.graphs)
        temp = info["chosen"]["temperature"]
        modes.profile(a.out, info, lambda r: engine.predict(r, temp))


if __name__ == "__main__":
    prune.runtime()
    p = argparse.ArgumentParser()
    p.add_argument("i", type=int)
    p.add_argument("out", type=Path)
    run(p.parse_args())

"""Keep Qwen's special tokens and byte alphabet while reducing BPE vocabulary and depth."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import prune
import tiny

ARMS = [(3, 0.25, 4e-5, style, 2048, 16) for style in ("json", "short", "json16", "short16")]


def compact(doc, n):
    model = doc["model"]
    old = model["vocab"]
    vocab = {k: i for k, i in old.items() if i < n}
    if len(vocab) != n or model["type"] != "BPE":
        raise ValueError("not a contiguous BPE vocabulary")

    def keep(pair):
        x, y = pair if isinstance(pair, list) else pair.split(" ")
        return x in vocab and y in vocab and x + y in vocab

    model["merges"] = [p for p in model["merges"] if keep(p)]
    model["vocab"] = vocab
    ids = list(range(n))
    for item in doc["added_tokens"]:
        ids.append(item["id"])
        item["id"] = len(ids) - 1
    return ids


class Shrink(tiny.Student):
    def __init__(self, base, arm):
        import torch
        from tokenizers import Tokenizer

        super().__init__(base, arm)
        if self.style.endswith("16"):
            doc = json.loads(self.tok.backend_tokenizer.to_str())
            ids = compact(doc, 16384)
            self.tok._tokenizer = Tokenizer.from_str(json.dumps(doc))
            self.net.embed_tokens = torch.nn.Embedding.from_pretrained(
                self.net.embed_tokens.weight[ids].detach().clone()
            )
            self.net.config.vocab_size = len(ids)
            prune.cut(self.net, [20])
            self.size = sum(p.numel() for p in self.net.parameters()) + self.head.numel()
            if self.size >= 500_000_000:
                raise ValueError(("size", self.size))

    def encode(self, r):
        import decision

        q = r["question"]
        menu = decision.options(q)
        keys = [k for k, _ in menu]
        if self.style.startswith("json"):
            system = "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter, with no explanation or reasoning."
            options = []
            for i, (key, v) in enumerate(menu):
                label = {"yes": "true", "no": "false"}.get(key, key) if q["type"] == "noul" else key
                options.append(dict(letter=decision.LETTERS[i], description=f"{label}: {v or key}"))
            text = json.dumps(
                dict(evidence=r["state"], criterion=q["instructions"], options=options),
                ensure_ascii=False,
            )
            prompt = self.tok.apply_chat_template(
                [dict(role="system", content=system), dict(role="user", content=text)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        else:
            text = "\n".join(
                f"{decision.LETTERS[i]}. {k}: {v or k}" for i, (k, v) in enumerate(menu)
            )
            prompt = f"{r['state']}\n\n{q['instructions']}\n{text}\nAnswer:"
        ids = self.tok.encode(prompt, add_special_tokens=False)
        if len(ids) > 8192:
            ids = ids[:4096] + ids[-4096:]
        return dict(
            ids=ids,
            keys=keys,
            kind=q["type"],
            target=[r["target"][k] for k in keys] if "target" in r else None,
        )


def run(a):
    import decision
    import modes

    profile = modes.profile

    def record(out, info, call):
        info.update(shrink=decision.sha(Path(__file__)))
        profile(out, info, call)

    with (
        patch.object(tiny, "Student", Shrink),
        patch.object(tiny, "ARMS", ARMS),
        patch.object(modes, "profile", record),
    ):
        tiny.run(a)


if __name__ == "__main__":
    prune.runtime()
    p = argparse.ArgumentParser()
    p.add_argument("i", type=int)
    p.add_argument("out", type=Path)
    run(p.parse_args())

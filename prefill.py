"""One-request noncausal attention with variable valid key lengths and context ablations."""

import json
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import dense_fit
import prune

# Variable-length flash, fused gate + up, finer shapes, prompt policy, choice order
ARMS = [
    (True, False, False, "all", "reverse"),
    (True, True, True, "all", "reverse"),
    (False, True, True, "all", "reverse"),
    (True, True, True, "extract85", "reverse"),
    (False, True, True, "extract70", "reverse"),
    (False, True, True, "compact", "reverse"),
    (True, True, True, "all", "length"),
    (False, False, True, "all", "original"),
]


def flash(module, query, key, value, attention_mask, scaling=None, **kw):
    import torch

    if query.size(0) != 1 or attention_mask is None or attention_mask.dtype != torch.bool:
        raise ValueError("expected a single right-padded prompt")
    n = query.size(2)
    cuq = torch.arange(2, dtype=torch.int32, device=query.device) * n
    cuk = torch.arange(2, dtype=torch.int32, device=query.device) * attention_mask.sum(
        dtype=torch.int32
    )
    q, k, v = (x[0].transpose(0, 1).contiguous() for x in (query, key, value))
    out = torch.ops.aten._flash_attention_forward.default(
        q, k, v, cuq, cuk, n, n, 0.0, False, False, scale=scaling
    )[0]
    return out.unsqueeze(0), None


def test_flash():
    import torch
    import torch.nn.functional as F

    errors = []
    torch.manual_seed(74)
    for n, m in ((128, 105), (512, 512), (1536, 1321)):
        q = torch.randn(1, 16, n, 256, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(2, 1, 4, n, 256, device="cuda", dtype=torch.bfloat16)
        keep = (torch.arange(n, device="cuda") < m)[None, None, None, :]
        target = F.scaled_dot_product_attention(
            q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), attn_mask=keep
        ).transpose(1, 2)
        actual = flash(None, q, k, v, keep, 0.0625)[0]
        err = float((actual - target).float().norm() / target.float().norm())
        if not 0 <= err < 0.015:
            raise ValueError(("attention mismatch", err))
        errors.append(err)
    return errors


def extract(q, ratio):
    """Extract ordered evidence spans, retaining endpoints, rare terms, constraints and numbers."""
    if len(q.state) < 2800:
        return q
    pieces = re.findall(r".{1,240}(?:\s+|$)|.{240}", q.state, re.S)
    if "".join(pieces) != q.state or len(pieces) < 6:
        return q

    def words(s):
        return set(re.findall(r"[a-z0-9_-]{3,}", s.lower()))

    keywords = words(q.instructions + " " + str(q.options))
    terms = [words(s) for s in pieces]
    freq = Counter(w for ws in terms for w in ws)

    def score(i):
        if i < 2 or i >= len(pieces) - 2:
            return float("inf")
        overlap = sum(1 / freq[w] for w in keywords & terms[i])
        rule = len(
            re.findall(
                r"\b(?:except|unless|must|only|however|effective|amended|override|shall)\b",
                pieces[i],
                re.I,
            )
        )
        return overlap + 0.15 * rule + 0.03 * min(10, len(re.findall(r"\d+", pieces[i])))

    keep = set(sorted(range(len(pieces)), key=score, reverse=True)[: round(ratio * len(pieces))])
    return replace(
        q,
        state="".join(
            s if i in keep else (" ... " if i - 1 in keep else "") for i, s in enumerate(pieces)
        ),
    )


def fused_mlp(m):
    import torch
    from torch.nn import functional as F

    weight = torch.cat([m.gate_proj.weight, m.up_proj.weight], dim=0)
    del m.gate_proj, m.up_proj

    def forward(x):
        gate, up = F.linear(x, weight).chunk(2, dim=-1)
        return m.down_proj(m.act_fn(gate) * up)

    m.forward = forward


def configure(net, arm):
    from torchcast_decision import model as tc

    va, fuse, fine, policy, order = arm
    errors = []
    if va:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        errors = test_flash()
        qwen.ALL_ATTENTION_FUNCTIONS.register("forge_varlen", flash)
        net.body.config._attn_implementation = "forge_varlen"
    if fuse:
        for layer in net.body.layers:
            fused_mlp(layer.mlp)
    if fine:
        tc.LENGTH_GRID = (
            tuple(range(96, 513, 32))
            + tuple(range(576, 1025, 64))
            + tuple(range(1152, 4097, 128))
            + tuple(range(4352, 8193, 256))
            + tuple(range(8704, 16385, 512))
        )
    prompt = net._prompt

    def render(q):
        if policy.startswith("extract"):
            q = extract(q, int(policy[7:]) / 100)
        elif policy == "compact":
            q = replace(q, state=re.sub(r"[ \t]+", " ", re.sub(r"\n{2,}", "\n", q.state)))
        return prompt(q)

    net._prompt = render
    if order != "reverse":
        import standalone
        from permute import reorder

        standalone.reorder = lambda r, _: reorder(r, order)
    return errors


def run(i, out):
    import torch

    net = dense_fit.load()
    with torch.no_grad():
        errors = configure(net, ARMS[i])
    info = dict(
        arm=ARMS[i],
        worker=dense_fit.sha(Path(__file__)),
        parent=dense_fit.MANIFEST,
        trainer=dense_fit.sha(Path(dense_fit.__file__)),
        attention_errors=errors,
    )
    print(json.dumps(info), flush=True)
    dense_fit.finish(net, out, info, save_model=False)


if __name__ == "__main__":
    prune.runtime()
    run(int(sys.argv[1]), Path(sys.argv[2]))

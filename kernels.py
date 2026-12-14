"""Inference-only kernels for right-padded, single-request Qwen3.5 classification."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _norm(x, w, y, eps: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, block)
    offsets = i * width + j
    a = tl.load(x + offsets, j < width, 0.0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(a * a, axis=0) / width + eps)
    weight = tl.load(w + j, j < width, 0.0).to(tl.float32)
    tl.store(y + offsets, (a * scale) * (1.0 + weight), j < width)


@triton.jit
def _gate(x, y, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * block + tl.arange(0, block)
    gate = tl.load(x + row * 2 * width + j, j < width, 0.0).to(tl.float32)
    up = tl.load(x + row * 2 * width + width + j, j < width, 0.0)
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(y + row * width + j, silu * up, j < width)


def rms(m):
    def forward(x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.shape[-1]
        _norm[(x.numel() // n,)](x, m.weight, y, m.eps, n, triton.next_power_of_2(n), num_warps=4)
        return y

    return forward


def swiglu(m):
    weight = torch.cat([m.gate_proj.weight, m.up_proj.weight], 0)
    del m.gate_proj, m.up_proj

    def forward(x):
        z = F.linear(x, weight)
        n = z.size(-1) // 2
        y = z.new_empty((*z.shape[:-1], n))
        _gate[(y.numel() // n, triton.cdiv(n, 1024))](z, y, n, 1024)
        return m.down_proj(y)

    return forward


def readout(layer):
    """Only the final valid query is consumed. All unpadded keys and values still participate."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import rotate_half

    m = layer.self_attn

    def rotary(x, c, s):
        d = c.size(-1)
        a = x[..., :d]
        return torch.cat((a * c.unsqueeze(2) + rotate_half(a) * s.unsqueeze(2), x[..., d:]), -1)

    def forward(hidden_states, position_embeddings, attention_mask=None, **kwargs):
        if (
            hidden_states.shape[0] != 1
            or attention_mask.dtype != torch.bool
            or attention_mask.ndim != 4
        ):
            raise ValueError("requires right-padded single prompt")
        n = hidden_states.shape[1]
        length = attention_mask.sum(dtype=torch.int32)
        last = (length - 1).view(1).long()
        h = layer.input_layernorm(hidden_states)
        c, s = position_embeddings
        q, g = m.q_proj(h.index_select(1, last)).view(1, 1, -1, 2 * m.head_dim).chunk(2, -1)
        q = rotary(m.q_norm(q), c.index_select(1, last), s.index_select(1, last))
        k = rotary(m.k_norm(m.k_proj(h).view(1, n, -1, m.head_dim)), c, s)
        v = m.v_proj(h).view(1, n, -1, m.head_dim)
        cu = torch.arange(2, dtype=torch.int32, device=h.device)
        a = torch.ops.aten._flash_attention_forward.default(
            q[0].contiguous(),
            k[0].contiguous(),
            v[0].contiguous(),
            cu,
            cu * length,
            1,
            n,
            0.0,
            False,
            False,
            scale=m.scaling,
        )[0]
        x = hidden_states.index_select(1, last) + m.o_proj(
            (a.unsqueeze(0) * g.sigmoid()).reshape(1, 1, -1)
        )
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        # Preserve shape for the caller's last-token gather. Other positions are never read.
        return x.expand(-1, n, -1)

    return forward


def optimize(net):
    body = net.body
    if body.layers[-1].block_type != "full_attention":
        raise ValueError("last layer")
    errors = []
    for i, layer in enumerate(body.layers):
        for m in (layer.input_layernorm, layer.post_attention_layernorm):
            norm = rms(m)
            if not i:
                x = torch.randn(
                    1, 128, body.config.hidden_size, device="cuda", dtype=torch.bfloat16
                )
                ref = m(x)
                errors.append(float((ref - norm(x)).float().norm() / ref.float().norm()))
            m.forward = norm
        if not i:
            ref = layer.mlp(x)
        layer.mlp.forward = swiglu(layer.mlp)
        if not i:
            errors.append(float((ref - layer.mlp(x)).float().norm() / ref.float().norm()))
    last = body.layers[-1]
    fast = readout(last)
    for n, length in [(128, 101), (512, 512)]:
        x = torch.randn(1, n, body.config.hidden_size, device="cuda", dtype=torch.bfloat16)
        pos = body.rotary_emb(x, torch.arange(n, device=x.device)[None, None, :].expand(3, 1, n))
        kwargs = dict(
            hidden_states=x,
            position_embeddings=pos,
            attention_mask=(torch.arange(n, device=x.device) < length)[None, None, None, :],
        )
        ref = last(**kwargs)[:, length - 1]
        errors.append(
            float((ref - fast(**kwargs)[:, length - 1]).float().norm() / ref.float().norm())
        )
    if not all(0 <= v < 0.015 for v in errors):
        raise ValueError(("kernel drift", errors))
    last.forward = fast
    return errors

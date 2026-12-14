# Running Forge 1.99B exactly as measured

This is the setup behind the reported numbers. Every serving setting is baked into the repository (`forge.json`, `decision_config.json`), so nothing needs to be configured.

## 1. Hardware

- One NVIDIA A100 PCIe 40 GB (any supported CUDA GPU works; latency was measured on this card)
- BF16 weights, one GPU, one request at a time (batch size 1)
- Peak memory is well under 40 GB; the weights are 3.98 GB

## 2. Environment

Python 3.12.15 and CUDA 12.1, with the exact versions in `requirements.txt`:

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

| Package | Version |
|---|---|
| torch | 2.5.1+cu121 |
| triton | 3.9.0 |
| transformers | 5.18.0 |
| flash-linear-attention | 0.6.0 |
| causal-conv1d | 1.7.0 |
| safetensors | 0.8.0 |
| tokenizers | 0.23.3 |
| numpy | 2.5.5 |

`accelerate` and `flash-attn` are **not** needed. The model makes no network calls at inference (`HF_HUB_OFFLINE=1` is set by the loader).

## 3. Weights

```sh
git clone https://github.com/deva670/forge-1.99B && cd forge-1.99B
python fetch_weights.py        # downloads the two v1.0 release parts, joins them, verifies the hash
sha256sum -c SHA256SUMS        # every line should report OK
```

## 4. Run

Command line, one JSON object per line with `id`, `state` and `question`:

```sh
python standalone.py < requests.jsonl > decisions.jsonl
```

JevBench harness:

```python
from standalone import Forge
from adapter import ForgeAdapter

adapter = ForgeAdapter(Forge())   # build once; reuse for every task
result = adapter.run(task)        # returns jevbench DecisionResult with native probabilities
```

## 5. Settings baked into the release (do not change)

| Setting | Value | Where |
|---|---|---|
| Choice-menu order at readout | reversed (`"reverse"`) | `standalone.py`, `forge.json` |
| Second pass on low confidence | off (`threshold: 0.0`, one forward pass) | `forge.json` |
| Fused prefill and Triton kernels | on (`fast`, `kernels: true`) | `forge.json` |
| Confidence calibration | power 0.4, bonus 0.5 | `forge.json` |
| Temperature | 0.9 for choice, yes/no and score | `decision_config.json` |
| Attention | non-causal full attention within the prompt | `decision_config.json` |
| Vocabulary | 65,536 BPE entries, rebuilt at startup | `forge.json` |

## 6. Timing

- Constructing `Forge()` loads the weights, configures the kernels and records CUDA graphs. Startup was excluded from the reported latency, so please build the engine once and time only `predict` / `adapter.run`.
- Latency covers rendering, tokenization, synchronized GPU inference and probability conversion.
- Triton kernel selection is pinned (`torchcast_decision/_pin_triton.py`), so repeated runs on the same GPU type give identical probabilities.

## 7. Reference numbers for a sanity check

On the 231-item public set in `fstandhartinger/jevbench@609a664` (`datasets/public/`), one A100 PCIe 40 GB:

| Correct | Brier | ECE10 | Mean | p50 | p95 | Over 10 s |
|---:|---:|---:|---:|---:|---:|---:|
| 213 / 231 | 0.1271 | 0.0144 | 26.3 ms | 9.9 ms | 92.6 ms | 0 |

If a public-set run differs noticeably from these numbers, the environment probably differs from the one above. Please contact the author before scoring the sealed set.

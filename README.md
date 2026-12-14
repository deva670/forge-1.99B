# Forge 1.99B

A text-only typed-decision ("System One") model with 1,990,677,184 parameters, decision readout included. It reads a state and a typed question (yes/no, choice or score) and returns one probability per option in a single forward pass. It never generates text.

**This model is derived from [torchcast-ai/torchcast-decision-4b](https://huggingface.co/torchcast-ai/torchcast-decision-4b) at revision `492bfb19662f3c6e601cc9c4bd2911ac95609ed4`.** It is released under Apache-2.0, the same licence as Torchcast. See `LICENSE` and `NOTICE`. Torchcast AI, Qwen and Alibaba Cloud have not endorsed it.

## What changed from the base

A decision model never writes text, so much of the generative capacity it inherits goes unused. Starting from the pinned Torchcast 4B checkpoint, Decision Forge:

1. removed eight decoder blocks, keeping 24 of 32;
2. removed the vision tower and the full 248k-token language head;
3. halved every feed-forward layer (4,608 of 9,216 channels kept), ranked by activation variance times squared output-column norm, with ridge reconstruction;
4. shrank the input vocabulary to 65,536 BPE entries plus special tokens;
5. merged two trained LoRA updates in BF16;
6. reversed the choice-menu order at readout and fitted confidence calibration (`calibration.py`).

The whole model is in this repository. No original checkpoint or adapter download is needed.

## Results

Measured with the pinned JevBench scorer (exact decisions, multiclass Brier, top-label ECE in ten bins) on the 231-item public set in [`fstandhartinger/jevbench@609a664`](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public). Each model ran on one A100 PCIe 40 GB in BF16.

| Model | Params | Correct /231 | Mean ms | p95 ms | Brier ↓ | ECE10 ↓ | OpenDecisions /331 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Torchcast 4B v1.3 (base) | 4.2B text body | 211 | 52.3 | — | .1107 | .0435 | — |
| Forge 3.31B (sibling release) | 3.31B | 217 | 36.08 | 130.29 | .0954 | .0174 | 284 |
| **Forge 1.99B** | **1.99B** | **213** | **26.32** | 92.62 | .1271 | **.0144** | 264 |

**Caveats, please read before quoting these numbers**

- **These are development scores, not leaderboard results.** Hundreds of configurations were compared on these same 231 public items, so the counts are in-sample estimates. The Benchmark Heaven board uses a different protocol (300 open and 1,200 sealed items), so the numbers above are not comparable to it.
- **Transfer is weaker than public accuracy.** On a separate 331-request OpenDecisions panel, which played no part in training, selection or calibration, this model scores 264 against 284 for Forge 3.31B. It holds up better on public JevBench than off it.
- Latency covers preprocessing and synchronized inference on a warm model. It excludes startup and file I/O, and it depends on hardware, kernels and prompt length.

## Usage

Requires Python 3.12 and a supported CUDA GPU. `requirements.txt` pins the exact versions used for the reported numbers (PyTorch 2.5.1+cu121, Triton 3.9.0, Transformers 5.18.0, flash-linear-attention 0.6.0, causal-conv1d 1.7.0). See `RUNNING.md` for the exact evaluation setup.

```sh
python fetch_weights.py      # downloads the 3.98 GB decoder from the v1.0 release and verifies it
sha256sum -c SHA256SUMS
python standalone.py < requests.jsonl
```

GitHub limits release files to 2 GiB, so `decoder/model.safetensors` ships as two parts attached to the [v1.0 release](https://github.com/deva670/forge-1.99B/releases/tag/v1.0). `fetch_weights.py` uses only the standard library: it checks each part, joins them and verifies the result against `SHA256SUMS`.

Each input line is a JSON object with `id`, `state` and `question`. For JevBench, import `Forge` from `standalone` and `ForgeAdapter` from `adapter`, then pass `Forge()` to `ForgeAdapter`. The tokenizer is rebuilt at startup from the included vocabulary. Only single text requests are supported, and inference computes only the final decision query in the last block.

## Files

- `decoder/`: decoder config; `fetch_weights.py` places the 24-block BF16 weights here
- `readout.safetensors`: the decision readout
- `torchcast_decision/`: rendering and attention library from the base (Apache-2.0)
- `standalone.py`, `adapter.py`: inference entry points
- `calibration.py`, `permute.py`, `prefill.py`, `kernels.py`: inference support
- `prune.py`, `shrink.py`, `dense_fit.py`, `tiny.py`: the build scripts that produced this checkpoint, included for provenance. They need the Decision Forge training environment and are not used at inference.
- `forge.json`: exact construction and serving settings
- `SHA256SUMS`: integrity manifest (covers the joined decoder weights)
- `fetch_weights.py`: weight download and verification

## Licence

Apache-2.0. Contains work copyright 2026 Torchcast AI, and work derived from Qwen/Qwen3.5-4B copyright 2026 Alibaba Cloud. See `LICENSE`, `LICENSE-qwen-Apache-2.0` and `NOTICE`.

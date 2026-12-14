"""Serve the merged text-only Decision Forge checkpoint. No model downloads."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")
import torch
from calibration import transform
from permute import reorder
from safetensors.torch import load_file
from torchcast_decision import model as tc
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel


class Forge(tc.TorchcastDecision):
    def __init__(self):
        root = Path(__file__).resolve().parent
        card = json.loads((root / "forge.json").read_text())
        self.model = card["job"]
        self.policy = card["parameters"]
        self._apply_settings(json.loads((root / "decision_config.json").read_text()))
        self.model_name = card["name"]
        self.threshold = card["threshold"]
        self.adjust = card["adjust"]
        self.rechecks = 0
        self.tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.letters = json.loads((root / "decision_config.json").read_text())["letter_token_ids"]
        if self.letters != tc.R.letter_ids(self.tok):
            raise ValueError("tokenizer mismatch")
        if card["vocab"]:
            from shrink import compact
            from tokenizers import Tokenizer

            doc = json.loads(self.tok.backend_tokenizer.to_str())
            ids = compact(doc, card["vocab"])
            self.tok._tokenizer = Tokenizer.from_str(json.dumps(doc))
            if len(self.tok) != len(ids) or self.letters != tc.R.letter_ids(self.tok):
                raise ValueError("compressed tokenizer")
        self.device = torch.device("cuda:0")
        torch.backends.cuda.enable_cudnn_sdp(False)
        self.body = Qwen3_5TextModel.from_pretrained(
            root / "decoder",
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": self.device},
        ).eval()
        self.letter_rows = load_file(str(root / "readout.safetensors"), device="cuda:0")["readout"]
        if (
            sum(p.numel() for p in self.body.parameters()) + self.letter_rows.numel()
            != card["count"]
            or len(self.body.layers) != 24
            or self.body.config.vocab_size != len(self.tok)
            and card["vocab"]
            or self.letter_rows.shape[0] != len(self.letters)
        ):
            raise ValueError("unexpected geometry")
        self._attach_vision(None, str(root), False, None, None)
        self.legacy_masks = tc._bidirectional_full_attention(self.body)
        self.pad = self.tok.pad_token_id
        self.budget = self.max_length = tc.R.BUDGET
        self.max_batch_tokens = 65536
        self._images = None
        self.graphs = {}
        tc.GRAPH_MAX_ROWS = 1
        tc.GRAPH_LONGEST = 4096
        self.errors = {}
        grid = tc.LENGTH_GRID
        try:
            with torch.no_grad():
                if card["fast"]:
                    import prefill

                    self.errors["flash"] = prefill.configure(self, card["fast"])
                if card["kernels"]:
                    import kernels

                    self.errors["fused"] = kernels.optimize(self)
                self._record_graphs()
        finally:
            tc.LENGTH_GRID = grid

    @torch.no_grad()
    def predict(self, row):
        if set(row) - {"id", "state", "question", "panel"}:
            raise ValueError("unexpected input field")
        p = self.view(row, "reverse")
        if row["question"]["type"] == "choice" and max(p.values()) < self.threshold:
            self.rechecks += 1
            other = self.view(row, "length")
            pooled = {k: (v * other[k]) ** 0.5 for k, v in p.items()}
            total = sum(pooled.values())
            if total:
                p = {k: v / total for k, v in pooled.items()}
        return transform(p, **self.adjust)

    def view(self, row, order):
        q = reorder(row, order)["question"]
        answers, _ = self.decide(row["state"], {"decision": q})
        ans = answers["decision"]
        p = (
            {"yes": ans["noul"], "no": 1 - ans["noul"]}
            if q["type"] == "noul"
            else ans["probabilities"]
        )
        return transform(p, **self.policy)


if __name__ == "__main__":
    engine = Forge()
    for line in sys.stdin:
        row = json.loads(line)
        print(
            json.dumps(dict(id=row["id"], probs=engine.predict(row)), allow_nan=False), flush=True
        )

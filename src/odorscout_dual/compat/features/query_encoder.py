"""Lazy, offline ESM-2 encoder for source-verified queries."""

import os
from pathlib import Path

import torch


def device_for(mode):
    if mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested and unavailable")
    device = torch.device(
        "cuda" if mode != "cpu" and torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        cap = min(12_000_000_000, 17_100_000_000 - (total - free))
        if cap < 2_500_000_000:
            if mode == "auto":
                return torch.device("cpu")
            raise RuntimeError("Insufficient free CUDA memory within 18 GB limit")
        torch.cuda.set_per_process_memory_fraction(cap / total)
    return device


class Encoder:
    def __init__(self, path, device):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoTokenizer, EsmModel

        if not Path(path).is_dir():
            raise FileNotFoundError(f"Offline ESM-2 directory missing: {path}")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            EsmModel.from_pretrained(
                path,
                local_files_only=True,
                add_pooling_layer=False,
                torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
            )
            .eval()
            .to(device)
        )

    @torch.inference_mode()
    def __call__(self, seq):
        ids = self.tokenizer(seq, return_tensors="pt").input_ids.to(self.device)
        if ids.shape[1] != len(seq) + 2:
            raise ValueError("Unexpected token count")
        raw = self.model(ids).last_hidden_state[0, 1:-1].float()
        if raw.shape != (len(seq), 1280) or not torch.isfinite(raw).all():
            raise ValueError("Invalid ESM features")
        return raw.mean(0).half().cpu().numpy().astype(
            "float32"
        ), raw.half().cpu().numpy()

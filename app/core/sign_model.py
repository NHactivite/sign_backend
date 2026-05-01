"""
app/core/sign_model.py
======================
Exact copy of SignLSTM + TemporalAttention from train.py (v4-fixed).
Must stay in sync with train.py so torch.load() restores weights without
shape mismatches.

Loaded once at startup via lifespan(), shared via app.state.predictor.
"""

import os
import json
import asyncio
import numpy as np
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.config import settings


# ─────────────────────────────────────────────────────────────
#  ARCHITECTURE  (copy from train.py — do not change)
# ─────────────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out):
        scores  = self.attn(lstm_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = (lstm_out * weights.unsqueeze(-1)).sum(dim=1)
        return context, weights


class SignLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes, dropout):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.attention = TemporalAttention(hidden_dim)
        self.norm      = nn.LayerNorm(hidden_dim)
        self.drop      = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        x      = self.input_proj(x)
        out, _ = self.lstm(x)
        ctx, _ = self.attention(out)
        ctx    = self.norm(ctx)
        ctx    = self.drop(ctx)
        return self.classifier(ctx)


# ─────────────────────────────────────────────────────────────
#  PREDICTOR
# ─────────────────────────────────────────────────────────────

class SignPredictor:
    """
    Wraps the trained SignLSTM for inference.
    Loaded once at startup, shared across all requests.
    """

    def __init__(self):
        self.model:       SignLSTM | None = None
        self.label_map:   dict            = {}   # int → gesture_key
        self.num_classes: int             = 0
        self.seq_len:     int             = 30
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.demo_mode = False

    async def load(self):
        label_map_path = settings.LABEL_MAP_PATH
        model_path     = settings.MODEL_PATH

        # ── Label map ────────────────────────────────────────
        if os.path.exists(label_map_path):
            with open(label_map_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.label_map   = {int(k): v for k, v in raw.items()}
            self.num_classes = len(self.label_map)
            print(f"✅  label_map.json loaded — {self.num_classes} signs")
        else:
            print(f"⚠️   {label_map_path} not found — demo mode")
            self.demo_mode = True
            self._setup_demo_labels()
            return

        # ── Model checkpoint ─────────────────────────────────
        if os.path.exists(model_path):
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._load_model, model_path)
        else:
            print(f"⚠️   {model_path} not found — demo mode")
            self.demo_mode = True

    def _load_model(self, model_path: str):
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        cfg  = ckpt.get("config", {})

        self.seq_len = cfg.get("seq_len", 30)
        self.model   = SignLSTM(
            input_dim  = cfg.get("input_dim",  159),
            hidden_dim = cfg.get("hidden_dim", 256),
            num_layers = cfg.get("num_layers", 3),
            num_classes= ckpt.get("num_classes", self.num_classes),
            dropout    = cfg.get("dropout",    0.3),
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        val_acc = ckpt.get("val_acc", 0.0)
        epoch   = ckpt.get("epoch",   "?")
        print(f"✅  model.pt loaded — epoch {epoch}  val_acc={val_acc*100:.1f}%")
        print(f"   Device: {self.device}")

    def _setup_demo_labels(self):
        demo = ["নমস্কাৰ", "ধন্যবাদ", "হয়", "নহয়", "সহায়", "পানী", "খাদ্য", "ঘৰ"]
        self.label_map   = {i: v for i, v in enumerate(demo)}
        self.num_classes = len(demo)

    def predict_batch(self, sequences: List[np.ndarray]) -> List[dict]:
        """
        Args:  list of np.ndarray, each (30, 159)
        Returns: list of {gesture_key, confidence, top3}
        """
        if self.demo_mode or self.model is None:
            return [self._mock_prediction() for _ in sequences]

        batch = torch.tensor(np.stack(sequences), dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(batch)
            probs  = F.softmax(logits, dim=1).cpu().numpy()

        results = []
        for prob in probs:
            top3_idx = np.argsort(prob)[-3:][::-1]
            results.append({
                "gesture_key": self.label_map.get(int(top3_idx[0]), "unknown"),
                "confidence":  float(prob[top3_idx[0]]),
                "top3": [
                    {"gesture_key": self.label_map.get(int(i), "unknown"),
                     "confidence":  round(float(prob[i]), 4)}
                    for i in top3_idx
                ],
            })
        return results

    def _mock_prediction(self) -> dict:
        import random
        idx = random.randint(0, self.num_classes - 1)
        conf = round(random.uniform(0.75, 0.99), 3)
        return {
            "gesture_key": self.label_map.get(idx, "demo"),
            "confidence":  conf,
            "top3":        [{"gesture_key": self.label_map.get(idx, "demo"), "confidence": conf}],
        }
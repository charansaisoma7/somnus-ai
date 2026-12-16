"""SomnusNet: multi-scale 1D-CNN epoch encoder + sequence model over L epochs.

Input  (B, L, 3000)  normalised single-channel EEG, L consecutive 30 s epochs
Output (B, L, 5)     per-epoch logits (Wake, N1, N2, N3, REM)
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from somnus.constants import EPOCH_SAMPLES, N_CLASSES


def _conv(cin: int, cout: int, k: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout),
        nn.GELU(),
    )


class Branch(nn.Module):
    """One temporal scale: wide strided conv -> pool -> two small convs -> pool."""

    def __init__(self, k1: int, s1: int, p1: int, k2: int, p2: int, ch: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            _conv(1, ch // 2, k1, s1),
            nn.MaxPool1d(p1, p1),
            nn.Dropout(dropout),
            _conv(ch // 2, ch, k2),
            _conv(ch, ch, k2),
            nn.MaxPool1d(p2, p2),
            nn.AdaptiveAvgPool1d(4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class EpochEncoder(nn.Module):
    """Three parallel branches with short (0.5 s), medium (1 s) and long (4 s) first kernels.

    Short kernels resolve spindles / alpha / beta; long kernels see slow waves
    and K-complexes. Each branch ends in adaptive pooling, so the encoder works
    for any epoch length >= ~10 s.
    """

    def __init__(self, ch: int = 64, emb_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                Branch(k1=50, s1=6, p1=8, k2=7, p2=4, ch=ch, dropout=dropout),
                Branch(k1=100, s1=12, p1=4, k2=7, p2=4, ch=ch, dropout=dropout),
                Branch(k1=400, s1=50, p1=4, k2=5, p2=2, ch=ch, dropout=dropout),
            ]
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(3 * ch * 4, emb_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (N, S) -> (N, emb)
        x = x.unsqueeze(1)
        return self.proj(torch.cat([b(x) for b in self.branches], dim=1))


class SomnusNet(nn.Module):
    def __init__(
        self,
        seq_len: int = 15,
        emb_dim: int = 128,
        enc_channels: int = 64,
        sequence: str = "lstm",
        hidden: int = 128,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.3,
        n_classes: int = N_CLASSES,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.sequence = sequence
        self.encoder = EpochEncoder(enc_channels, emb_dim, dropout)
        if sequence == "lstm":
            self.seq: nn.Module = nn.LSTM(
                emb_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True
            )
            seq_out = 2 * hidden
        elif sequence == "transformer":
            self.pos = nn.Parameter(torch.zeros(1, 64, emb_dim))
            layer = nn.TransformerEncoderLayer(
                emb_dim, heads, dim_feedforward=2 * emb_dim, dropout=dropout, batch_first=True
            )
            self.seq = nn.TransformerEncoder(layer, layers)
            seq_out = emb_dim
        else:
            raise ValueError(f"unknown sequence model {sequence!r}")
        self.drop = nn.Dropout(dropout)
        # Skip connection: the head sees both the per-epoch embedding and its context.
        self.head = nn.Linear(seq_out + emb_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, s = x.shape
        emb = self.encoder(x.reshape(b * length, s)).reshape(b, length, -1)
        if self.sequence == "lstm":
            ctx, _ = self.seq(emb)
        else:
            ctx = self.seq(emb + self.pos[:, :length])
        return self.head(self.drop(torch.cat([ctx, emb], dim=-1)))

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> SomnusNet:
        m = cfg["model"]
        return cls(
            seq_len=int(m["seq_len"]),
            emb_dim=int(m.get("emb_dim", 128)),
            enc_channels=int(m.get("enc_channels", 64)),
            sequence=str(m.get("sequence", "lstm")),
            hidden=int(m.get("hidden", 128)),
            layers=int(m.get("layers", 1)),
            heads=int(m.get("heads", 4)),
            dropout=float(m.get("dropout", 0.3)),
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def example_input(seq_len: int, batch: int = 2) -> torch.Tensor:
    return torch.randn(batch, seq_len, EPOCH_SAMPLES)

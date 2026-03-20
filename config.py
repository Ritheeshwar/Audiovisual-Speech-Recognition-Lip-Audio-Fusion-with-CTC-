"""
Centralised configuration for the AVSR project.
Edit values here to tune the model or training run.
"""

from dataclasses import dataclass, field
import torch


@dataclass
class CFG:
    # ── Device ───────────────────────────────────────────────────────────────
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
    seed: int = 42

    # ── Audio ─────────────────────────────────────────────────────────────────
    sample_rate: int = 16_000
    n_mels: int = 80
    win_length: int = 400       # 25 ms @ 16 kHz
    hop_length: int = 160       # 10 ms @ 16 kHz
    audio_seconds: float = 2.0  # 2 s → ~200 spectrogram frames

    # ── Video (lip region) ────────────────────────────────────────────────────
    n_frames: int = 16
    frame_h: int = 64
    frame_w: int = 64

    # ── Model dimensions ──────────────────────────────────────────────────────
    audio_feat_dim: int = 256
    video_feat_dim: int = 256
    fusion_dim: int = 512
    transformer_nhead: int = 8
    transformer_layers: int = 3

    # ── Vocabulary ────────────────────────────────────────────────────────────
    # char-level: space + apostrophe + a-z  (blank id = 0, reserved for CTC)
    vocab: str = " abcdefghijklmnopqrstuvwxyz'"
    blank_id: int = 0

    # ── Training ──────────────────────────────────────────────────────────────
    batch_size: int = 8
    lr: float = 3e-4
    epochs: int = 3
    max_target_len: int = 16   # max chars per transcript (dummy data)
    clip_grad_norm: float = 1.0

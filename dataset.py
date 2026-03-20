"""
Synthetic dataset for pipeline validation.

Replace DummyAudioVisualDataset with your own real dataset class that
returns the same dictionary schema:
    {
        "audio":      torch.Tensor  [n_mels, T]     log-mel spectrogram
        "video":      torch.Tensor  [T_vid, H, W]   grayscale lip frames (0-1)
        "transcript": str                            ground-truth text
        "tgt_ids":    torch.LongTensor               char indices (CTC labels, ≥1)
    }
"""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram

from config import CFG

cfg = CFG()

# ── Vocabulary helpers ────────────────────────────────────────────────────────
vocab_chars = list(cfg.vocab)
stoi = {c: i + 1 for i, c in enumerate(vocab_chars)}  # 1-indexed (0 = blank)
itos = {i + 1: c for i, c in enumerate(vocab_chars)}
vocab_size = len(stoi) + 1  # +1 for CTC blank


class DummyAudioVisualDataset(Dataset):
    """
    Synthetic audio-visual dataset for smoke-testing the pipeline.

    Each sample contains:
    - A sine wave (random frequency) with Gaussian noise → log-mel spectrogram
    - A moving white square on a noisy background → lip proxy frames
    - A random character sequence as the target transcript
    """

    def __init__(self, n_samples: int = 200):
        self.n = n_samples
        self.audio_len = int(cfg.sample_rate * cfg.audio_seconds)
        self.melspec = MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.win_length,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
        )
        self.to_db = AmplitudeToDB()
        self.data = [self._create_sample(i) for i in range(self.n)]

    def _create_sample(self, idx: int) -> dict:
        # ── Audio ─────────────────────────────────────────────────────────────
        t = np.linspace(0, cfg.audio_seconds, self.audio_len, endpoint=False)
        freq = np.random.uniform(100, 800)
        audio = (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        audio += 0.02 * np.random.randn(self.audio_len).astype(np.float32)
        audio_tensor = torch.tensor(audio)
        mel = self.melspec(audio_tensor)
        mel = self.to_db(mel)  # [n_mels, T]

        # ── Video ─────────────────────────────────────────────────────────────
        frames = np.zeros((cfg.n_frames, cfg.frame_h, cfg.frame_w), dtype=np.float32)
        sx = np.random.randint(4, 12)
        sy = np.random.randint(4, 12)
        for f in range(cfg.n_frames):
            cx = int((cfg.frame_w - 1) * ((f / cfg.n_frames) * 0.8 + 0.1)) + np.random.randint(-2, 3)
            cy = int((cfg.frame_h - 1) * (0.5 + 0.1 * np.sin(2 * math.pi * f / cfg.n_frames)))
            x0, x1 = max(0, cx - sx), min(cfg.frame_w, cx + sx)
            y0, y1 = max(0, cy - sy), min(cfg.frame_h, cy + sy)
            frames[f, y0:y1, x0:x1] = 0.8 + 0.2 * np.random.rand()
            frames[f] += 0.05 * np.random.randn(cfg.frame_h, cfg.frame_w)
        frames = np.clip(frames, 0.0, 1.0)
        video_tensor = torch.tensor(frames)  # [T, H, W]

        # ── Transcript ────────────────────────────────────────────────────────
        tgt_len = np.random.randint(3, cfg.max_target_len + 1)
        chars = [random.choice(vocab_chars) for _ in range(tgt_len)]
        transcript = "".join(chars)
        tgt_ids = [stoi[ch] for ch in transcript]

        return {
            "audio": mel,
            "video": video_tensor,
            "transcript": transcript,
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long),
        }

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        return self.data[idx]


def collate_fn(batch: list) -> dict:
    """
    Pad audio and video to the longest sequence in the batch.
    Concatenate targets for CTC loss.
    """
    max_T = max(x["audio"].shape[1] for x in batch)
    max_vidT = max(x["video"].shape[0] for x in batch)

    audios, videos, targets, target_lens, input_lens = [], [], [], [], []

    for x in batch:
        a = x["audio"]
        pad = max_T - a.shape[1]
        if pad > 0:
            a = F.pad(a, (0, pad))
        audios.append(a.unsqueeze(0))  # 1 x n_mels x T

        v = x["video"]
        padv = max_vidT - v.shape[0]
        if padv > 0:
            v = F.pad(v, (0, 0, 0, 0, 0, padv))
        videos.append(v.unsqueeze(0))  # 1 x T x H x W

        targets.append(x["tgt_ids"])
        target_lens.append(len(x["tgt_ids"]))
        input_lens.append(a.shape[1])

    return {
        "audio": torch.cat(audios, dim=0),           # B x n_mels x T
        "video": torch.cat(videos, dim=0),            # B x T x H x W
        "targets": torch.cat(targets, dim=0),         # sum(target_lens)
        "target_lens": torch.tensor(target_lens, dtype=torch.long),
        "input_frame_lens": torch.tensor(input_lens, dtype=torch.long),
    }

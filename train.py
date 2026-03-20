"""
Training script for the AVSR fusion model.

Usage:
    python train.py
    python train.py --epochs 10 --batch_size 16 --lr 1e-4
"""

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CFG
from dataset import DummyAudioVisualDataset, collate_fn, itos, vocab_size
from model import FusionASRModel
from utils import greedy_ctc_decode, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train AVSR model")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--n_samples", type=int, default=256, help="Dummy dataset size")
    parser.add_argument("--save_path", type=str, default="avsr_model.pt")
    return parser.parse_args()


def train(cfg: CFG, n_samples: int = 256, save_path: str = "avsr_model.pt"):
    set_seed(cfg.seed)
    device = cfg.device
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    ds = DummyAudioVisualDataset(n_samples=n_samples)
    loader = DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = FusionASRModel(vocab_size=vocab_size, blank_id=cfg.blank_id).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    ctc_loss = nn.CTCLoss(blank=cfg.blank_id, zero_infinity=True)

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    for epoch in range(1, cfg.epochs + 1):
        epoch_loss = 0.0

        for batch_idx, batch in enumerate(loader):
            audio = batch["audio"].to(device)           # B x n_mels x T
            video = batch["video"].to(device)           # B x T_vid x H x W
            targets = batch["targets"].to(device)
            target_lens = batch["target_lens"].to(device)

            logits, _ = model(audio, video)             # T x B x vocab
            T, B, C = logits.shape
            log_probs = F.log_softmax(logits, dim=-1)

            input_lengths = torch.full((B,), T, dtype=torch.long, device=device)
            loss = ctc_loss(log_probs, targets, input_lengths, target_lens)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad_norm)
            optimizer.step()

            epoch_loss += loss.item()

            if (batch_idx + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    sample_logits, _ = model(audio[:2], video[:2])
                    preds = greedy_ctc_decode(sample_logits, itos, cfg.blank_id)
                    refs = []
                    idx = 0
                    for l in target_lens[:2].tolist():
                        refs.append("".join([itos[int(x.item())] for x in targets[idx : idx + l]]))
                        idx += l
                print(
                    f"Epoch {epoch}  Batch {batch_idx+1:3d}  "
                    f"Loss {loss.item():.4f}  "
                    f"Ref0='{refs[0]}'  Pred0='{preds[0]}'"
                )
                model.train()

        print(f"── Epoch {epoch} avg loss: {epoch_loss / len(loader):.4f} ──")

    # ── Save ──────────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved to {save_path}")

    # ── Quick inference demo ──────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        print("\nInference on 4 samples:")
        for i in range(4):
            ex = ds[i]
            a = ex["audio"].unsqueeze(0).to(device)
            v = ex["video"].unsqueeze(0).to(device)
            logits, _ = model(a, v)
            pred = greedy_ctc_decode(logits, itos, cfg.blank_id)[0]
            print(f"  Sample {i}  ref='{ex['transcript']}'  pred='{pred}'")


if __name__ == "__main__":
    args = parse_args()
    cfg = CFG()

    # Override config with CLI args if provided
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr

    train(cfg, n_samples=args.n_samples, save_path=args.save_path)

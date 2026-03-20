"""
Audiovisual Speech Recognition (AVSR) Model
Audio Spectrogram CNN + Lip 3D CNN + Transformer Fusion + CTC Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG

cfg = CFG()


class AudioEncoder(nn.Module):
    """
    2D CNN encoder over log-mel spectrogram. Produces per-time-step features.

    Input:  B x n_mels x T
    Output: B x T' x audio_feat_dim
    """

    def __init__(self, n_mels: int = cfg.n_mels, out_dim: int = cfg.audio_feat_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(2, 1), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 1), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.project = nn.Conv1d(
            128 * (n_mels // 4 if n_mels % 4 == 0 else 128 // 1), out_dim, kernel_size=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, M, T = x.shape
        x = x.unsqueeze(1)                         # B x 1 x M x T
        x = self.conv(x)                           # B x C x M' x T'
        C, Mp, Tp = x.shape[1], x.shape[2], x.shape[3]
        x = x.permute(0, 3, 1, 2).contiguous()    # B x Tp x C x Mp
        x = x.view(B, Tp, C * Mp)                 # B x Tp x (C*Mp)
        x = self.project(x.permute(0, 2, 1))      # B x out_dim x Tp
        x = x.permute(0, 2, 1)                    # B x Tp x out_dim
        return x


class VideoEncoder(nn.Module):
    """
    3D CNN encoder for short lip-region video clips.

    Input:  B x T x H x W  (grayscale)
    Output: B x T' x video_feat_dim
    """

    def __init__(self, in_ch: int = 1, out_dim: int = cfg.video_feat_dim):
        super().__init__()
        self.net3d = nn.Sequential(
            nn.Conv3d(in_ch, 16, kernel_size=(3, 5, 5), padding=(1, 2, 2), stride=(1, 2, 2)),
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1, stride=(1, 2, 2)),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1, stride=(1, 1, 1)),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool3d((None, 1, 1))  # preserve time, pool spatial
        self.project = nn.Linear(64, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H, W = x.shape
        x = x.unsqueeze(1)       # B x 1 x T x H x W
        x = self.net3d(x)        # B x C x T' x H' x W'
        x = self.pool(x)         # B x C x T' x 1 x 1
        x = x.squeeze(-1).squeeze(-1)  # B x C x T'
        x = x.permute(0, 2, 1)   # B x T' x C
        x = self.project(x)      # B x T' x out_dim
        return x


class FusionASRModel(nn.Module):
    """
    Multimodal fusion model for audiovisual speech recognition.

    Architecture:
        AudioEncoder  (2D CNN on log-mel spectrogram)
        VideoEncoder  (3D CNN on lip frames)
        Linear fusion projection
        Transformer encoder
        Linear classifier -> CTC logits
    """

    def __init__(self, vocab_size: int, blank_id: int = 0):
        super().__init__()
        self.audio_enc = AudioEncoder(n_mels=cfg.n_mels, out_dim=cfg.audio_feat_dim)
        self.video_enc = VideoEncoder(in_ch=1, out_dim=cfg.video_feat_dim)
        self.fusion_proj = nn.Linear(cfg.audio_feat_dim + cfg.video_feat_dim, cfg.fusion_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.fusion_dim,
            nhead=cfg.transformer_nhead,
            dim_feedforward=cfg.fusion_dim * 4,
            dropout=0.1,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.transformer_layers)
        self.classifier = nn.Linear(cfg.fusion_dim, vocab_size)
        self.blank_id = blank_id

    def forward(
        self, audio_spec: torch.Tensor, video_frames: torch.Tensor
    ):
        """
        Args:
            audio_spec:   B x n_mels x T_spec
            video_frames: B x T_vid x H x W

        Returns:
            logits:        T_out x B x vocab_size  (CTC format)
            input_lengths: B  (uniform sequence length T_out)
        """
        a_feats = self.audio_enc(audio_spec)   # B x Ta x audio_feat_dim
        v_feats = self.video_enc(video_frames)  # B x Tv x video_feat_dim

        # Align time dimensions via linear interpolation
        Ta = a_feats.shape[1]
        Tv = v_feats.shape[1]
        if Ta != Tv:
            if Ta > Tv:
                v_feats = F.interpolate(
                    v_feats.permute(0, 2, 1), size=Ta, mode="linear", align_corners=False
                ).permute(0, 2, 1)
            else:
                a_feats = F.interpolate(
                    a_feats.permute(0, 2, 1), size=Tv, mode="linear", align_corners=False
                ).permute(0, 2, 1)

        T = a_feats.shape[1]
        fused = torch.cat([a_feats, v_feats], dim=-1)  # B x T x (A+V)
        fused = self.fusion_proj(fused)                 # B x T x fusion_dim

        x = fused.permute(1, 0, 2)        # T x B x fusion_dim
        x = self.transformer(x)            # T x B x fusion_dim
        logits = self.classifier(x)        # T x B x vocab_size

        input_lengths = torch.full(
            (audio_spec.shape[0],), T, dtype=torch.long, device=audio_spec.device
        )
        return logits, input_lengths

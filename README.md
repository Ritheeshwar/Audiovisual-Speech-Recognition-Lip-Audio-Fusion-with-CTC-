# Audiovisual Speech Recognition (AVSR)

Prototype implementation of **multimodal speech recognition** that fuses lip movements and audio spectrograms using a CNN + Transformer architecture trained with CTC loss.

```
Audio (log-mel spectrogram) ──► 2D CNN Encoder ──┐
                                                   ├──► Concat ──► Transformer ──► CTC Logits
Video (lip frames)          ──► 3D CNN Encoder ──┘
```

---

## Architecture

| Component | Details |
|---|---|
| **Audio Encoder** | 2D CNN over log-mel spectrogram → per-frame features |
| **Video Encoder** | 3D CNN over grayscale lip-region frames → per-frame features |
| **Fusion** | Time-aligned concatenation + linear projection |
| **Transformer** | Multi-head self-attention encoder (3 layers, 8 heads) |
| **Decoder** | Linear classifier → greedy CTC decoding |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> GPU strongly recommended. On Google Colab: **Runtime → Change runtime type → GPU**

### 2. Train (synthetic data)

```bash
python train.py
```

Optional flags:

```bash
python train.py --epochs 10 --batch_size 16 --lr 1e-4 --n_samples 512
```

The model checkpoint is saved to `avsr_model.pt` by default.

---

## Project Structure

```
avsr/
├── src/
│   ├── config.py       # CFG dataclass — all hyperparameters in one place
│   ├── dataset.py      # DummyAudioVisualDataset + collate_fn
│   ├── model.py        # AudioEncoder, VideoEncoder, FusionASRModel
│   └── utils.py        # greedy_ctc_decode, set_seed
├── train.py            # End-to-end training + quick inference demo
├── requirements.txt
└── README.md
```

---

## Configuration

All hyperparameters live in `src/config.py` (`CFG` dataclass):

```python
@dataclass
class CFG:
    # Audio
    sample_rate: int = 16_000
    n_mels:      int = 80
    # Video
    n_frames: int = 16
    frame_h:  int = 64
    frame_w:  int = 64
    # Model
    audio_feat_dim:    int = 256
    video_feat_dim:    int = 256
    fusion_dim:        int = 512
    transformer_nhead: int = 8
    transformer_layers: int = 3
    # Training
    batch_size: int = 8
    lr:         float = 3e-4
    epochs:     int = 3
```

---

## Using a Real Dataset

Replace `DummyAudioVisualDataset` in `src/dataset.py` with your own `Dataset` subclass. Each `__getitem__` must return:

```python
{
    "audio":      torch.Tensor,     # [n_mels, T]       log-mel spectrogram
    "video":      torch.Tensor,     # [T_vid, H, W]     grayscale lip frames (0–1)
    "transcript": str,              # ground-truth text
    "tgt_ids":    torch.LongTensor, # char indices ≥ 1  (0 is reserved for CTC blank)
}
```

Recommended real datasets:
- [LRS2](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs2.html) — BBC lip-reading sentences
- [LRS3](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs3.html) — TED/TEDx utterances
- [GRID](https://spandh.dcs.shef.ac.uk/gridcorpus/) — controlled lab corpus

---

## License

MIT

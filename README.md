# Joint Modality- and View-Aware Positional Residuals (MVPR)

Code for the anonymous ICLR 2027 submission *Joint Modality- and View-Aware Positional Residuals for Any-Scenario Person Re-Identification*.

MVPR has two components on top of a CLIP ViT-B/16 baseline:

- **MPRC** (Modality-Aware Positional Residual Correction): one zero-initialized positional residual per modality (RGB, NIR, TIR) and transformer block; before block *l* the adjacent difference of the residuals of the image's modality is added to the tokens.
- **TGVA** (Text-Guided View Alignment): six learnable modality-view prompts give text anchors through the frozen CLIP text encoder. Every image is encoded twice (residuals disabled / enabled); aerial images are assigned their aerial anchor without residuals and the ground anchor with residuals, ground images the ground anchor in both passes.

This repository reproduces the progressive component ablation on WHU-MARS-1000 (AS-ReID protocol).

| Config | MPRC | TGVA | mAP | R-1 | R-5 | R-10 |
|---|:-:|:-:|---:|---:|---:|---:|
| [`configs/baseline.yml`](configs/baseline.yml) | | | 11.99 | 31.10 | 48.57 | 56.69 |
| [`configs/mprc.yml`](configs/mprc.yml) | ✓ | | 12.75 | 33.47 | 50.07 | 57.74 |
| [`configs/mvpr.yml`](configs/mvpr.yml) | ✓ | ✓ | 14.42 | 37.16 | 54.10 | 61.83 |

The three configs differ only in `MODEL.MPRC`, `MODEL.TGVA` and the TGVA settings (`MODEL.TGVA_*`, `SOLVER.TGVA_WEIGHT`).

## Requirements

#### Environment

```bash
conda create -n mvpr python=3.10 -y && conda activate mvpr
pip install -r requirements.txt
```

`requirements.txt` pins the versions we used (Python 3.10, PyTorch 2.2.2, torchvision 0.17.2). The code also runs with recent PyTorch 2.x releases (e.g. PyTorch 2.14 with Python 3.12), which newer GPUs require.

#### Dataset

- [WHU-MARS](https://github.com/msm8976/WHU-MARS#whu-mars-dataset) (access is granted by the dataset authors on request)

Expected layout (the default split directory is `WHU-MARS`, i.e. WHU-MARS-1000):

```
<ROOT_DIR>/WHU-MARS/
    train/{RGB,IR,Thermal}/*.jpg
    query/{RGB,IR,Thermal}/*.jpg
    test/{RGB,IR,Thermal}/*.jpg
```

#### Pre-trained model

- [CLIP ViT-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) (`ViT-B-16.pt`, the OpenAI release). It initializes the image encoder and the frozen text encoder.

#### Config

Please modify the dataset path (`DATASETS.ROOT_DIR`) and the pre-trained weight path (`MODEL.PRETRAIN_PATH`) in `configs/*.yml`, or pass them on the command line as below.

## Training

The three models above were each trained on a single NVIDIA A800 GPU with mixed precision. A batch holds 16 identities × 4 images for each of the three modalities (192 images); with TGVA every image is encoded twice.

```bash
python train.py --config_file configs/baseline.yml DATASETS.ROOT_DIR /path/to/datasets MODEL.PRETRAIN_PATH /path/to/ViT-B-16.pt
python train.py --config_file configs/mprc.yml     DATASETS.ROOT_DIR /path/to/datasets MODEL.PRETRAIN_PATH /path/to/ViT-B-16.pt
python train.py --config_file configs/mvpr.yml     DATASETS.ROOT_DIR /path/to/datasets MODEL.PRETRAIN_PATH /path/to/ViT-B-16.pt
```

Training runs for 60 epochs, evaluates every 10 epochs and saves `logs/<config>/transformer_60.pth`. The seed is fixed (`SOLVER.SEED 1234`), but some CUDA kernels (e.g. atomic additions in the backward pass) are not deterministic, so numbers can differ slightly between runs, GPUs and software versions.

At the end of every epoch, training also atomically updates
`logs/<config>/checkpoint_last.pth`. This full-state checkpoint contains the
model, optimizers, AMP scaler, completed epoch and random-number-generator
states. Resume from the next epoch without changing the original schedule:

```bash
python train.py --config_file configs/mvpr.yml \
  DATASETS.ROOT_DIR /path/to/datasets \
  MODEL.PRETRAIN_PATH /path/to/ViT-B-16.pt \
  SOLVER.RESUME logs/mvpr/checkpoint_last.pth
```

`transformer_60.pth` remains the evaluation-only model file; it is not a full
training checkpoint and cannot be passed to `SOLVER.RESUME`.

## Evaluation

```bash
python test.py --config_file configs/mvpr.yml DATASETS.ROOT_DIR /path/to/datasets MODEL.PRETRAIN_PATH /path/to/ViT-B-16.pt TEST.WEIGHT logs/mvpr/transformer_60.pth
```

Queries of every modality are matched against the gallery images of all modalities and viewpoints (AS-ReID); gallery images taken by the query's camera are excluded. The last lines of the log (`mAP`, `CMC curve, Rank-1/5/10`, `mINP`) are the numbers in the table above. The same run also logs every aerial/ground view pair (`View (Q:A, G:G)`, A = aerial, G = ground) and every query/gallery modality pair (`Pair (Q:IR, G:RGB)`; the folders `IR` and `Thermal` hold the NIR and TIR images). Adding `DATASETS.PROTOCOL GD` evaluates the same model on the ground-daytime subset (WHU-MARS-1000-GD).

## Code structure

| Component | File |
|---|---|
| MPRC residuals and their injection | `model/backbones/vit_pytorch.py` (`VisionTransformer`) |
| TGVA prompts and frozen text encoder | `model/backbones/clip_text.py` (`ViewPrompts`, `CLIPTextEncoder`) |
| Paired forward passes (residuals disabled / enabled) | `model/make_model.py` (`build_transformer._forward_train`) |
| TGVA loss | `loss/tgva_loss.py` |
| Identity losses (cross-entropy + triplet) | `loss/make_loss.py`, `loss/triplet_loss.py` |
| Two learning rates, warm-up + cosine schedule | `solver/` |
| Training loop and evaluation | `processor/processor.py`, `utils/metrics.py` |

## Acknowledgement

- The implementation is built on [TransReID](https://github.com/damo-cv/TransReID) and the [WHU-MARS](https://github.com/msm8976/WHU-MARS) (UAD) codebase.
- `model/backbones/clip_tokenizer.py` and its BPE vocabulary are from [CLIP](https://github.com/openai/CLIP); the ViT and scheduler code is adapted from [timm](https://github.com/huggingface/pytorch-image-models).

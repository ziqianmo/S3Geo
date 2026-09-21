# S³Geo: Structure-Semantic Synergistic Learning for Cross-View Geo-Localization

**Official PyTorch implementation of our ACM Multimedia 2026 paper.**

Ziqian Mo, Hill Zhang, Haosheng Tan, Ling Li, and Jiaheng Wei<br>
*[S³Geo: Structure-Semantic Synergistic Learning for Cross-View Geo-Localization](https://doi.org/10.1145/3767308.3836314)*<br>
Proceedings of the 34th ACM International Conference on Multimedia (MM '26), 2026.

**[Paper](https://doi.org/10.1145/3767308.3836314) · [Model weights](https://drive.google.com/file/d/1J2suyYKnoUuLMV_XdgFCDWpTc8kz9ivs/view?usp=drive_link) · [Citation](#citation)**

## Overview

Cross-view geo-localization retrieves a satellite image corresponding to a drone observation. Changes in viewpoint and scale make local structures difficult to align, while visually similar regions may have different semantic identities. S³Geo addresses both sources of ambiguity by combining structural matching with semantic knowledge distillation.

![Illustration of structural and semantic challenges in drone-to-satellite matching](assets/motivation.png)

*Figure 1. Cross-view matching can miss discriminative local structures or confuse visually similar regions with different semantics.*

## Method

S³Geo uses a shared DINO-based visual encoder for drone and satellite images. Its learning objective has three complementary components:

1. **Global alignment** learns a shared retrieval space with contrastive and identity-classification objectives.
2. **Decoupled Query Pooling (DQP)** extracts complementary regional features through learnable queries, attention diversity, and optimal-transport-based alignment.
3. **Semantic Knowledge Distillation (SKD)** transfers feature-level and relation-level information from a frozen CLIP teacher to the student encoder.

![S³Geo framework showing global alignment, decoupled query pooling, and semantic knowledge distillation](assets/framework.png)

*Figure 2. S³Geo combines global alignment, region-level structural learning, and semantic distillation. The CLIP teacher is used during training.*

## Getting started

### Installation

Use Python 3.8 or newer and a PyTorch-compatible environment. A CUDA-capable GPU is recommended for training.

```bash
git clone https://github.com/ziqianmo/S3Geo.git
cd S3Geo
pip install -r requirements.txt
```

### Datasets

Download [University-1652](https://github.com/layumi/University1652-Baseline) and/or [SUES-200](https://github.com/Reza-Stu/SUES-200), then organize the data under `data/` as expected by the scripts:

```text
data/
├── University-Release/
│   ├── train/{satellite,drone}/
│   └── test/{query_drone,gallery_satellite,query_satellite,gallery_drone}/
└── SUES-200-512x512/
    ├── train/{150,200,250,300}/{satellite,drone}/
    └── test/{150,200,250,300}/{query_drone,gallery_satellite,query_satellite,gallery_drone}/
```

Each view directory contains location-ID subdirectories with the corresponding images. Adjust the paths in the selected script if your dataset layout differs.

### Released model weights

Download the [trained S³Geo checkpoint](https://drive.google.com/file/d/1J2suyYKnoUuLMV_XdgFCDWpTc8kz9ivs/view?usp=drive_link) and place it in `checkpoints/`. In the relevant evaluation script, set `checkpoint_start` to the downloaded file and keep the model configuration consistent with the checkpoint.

```python
checkpoint_start = './checkpoints/your_checkpoint.pth'
```

The released S³Geo checkpoint is distinct from the DINO backbone and CLIP teacher weights used to initialize training. See [Backbone and teacher initialization](#backbone-and-teacher-initialization) for those settings.

## Training and evaluation

Configuration is defined near the top of each script. Before running it, set the dataset path, retrieval direction, GPU and batch settings, and pretrained-weight source. For DINOv3 patch-16 models, `img_size` must be divisible by 16.

| Dataset / protocol | Train | Evaluate |
| --- | --- | --- |
| University-1652 | `python train_university.py` | `python eval_university.py` |
| SUES-200 | `python train_sues200.py` | `python eval_sues200.py` |
| University-1652 → SUES-200 | — | `python eval_cross_region.py` |

For University-1652, select `U1652-D2S` or `U1652-S2D` in the script's `dataset` setting. For SUES-200, select `D2S` or `S2D` and set `altitude` to 150, 200, 250, or 300. Cross-region evaluation loads a University-1652-trained checkpoint on SUES-200 while skipping dataset-specific classifier weights.

Training saves checkpoints under `checkpoints/<model_name>/<timestamp>/`. Set `checkpoint_start` in an evaluation script before running it.

### Backbone and teacher initialization

The scripts expose separate settings for the DINO student backbone and, during training with `use_distillation=True`, the CLIP teacher:

| Setting | Supported source |
| --- | --- |
| `dino_pretrained` | `'hf'` (Hugging Face via `timm`), `'modelscope'`, or a local DINO checkpoint path |
| `clip_pretrained` | `'openai'`, `'hf'`, or a local OpenAI CLIP `.pt` path |

If a model is already cached locally, point the corresponding setting to that file. Evaluation loads the S³Geo checkpoint through `checkpoint_start`; it does not instantiate the CLIP teacher.

## Citation

If you use S³Geo in your research, please cite:

```bibtex
@inproceedings{mo2026s3geo,
  title     = {{S3Geo}: Structure-Semantic Synergistic Learning for Cross-View Geo-Localization},
  author    = {Mo, Ziqian and Zhang, Hill and Tan, Haosheng and Li, Ling and Wei, Jiaheng},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  address   = {Rio de Janeiro, Brazil},
  publisher = {ACM},
  doi       = {10.1145/3767308.3836314}
}
```

## Acknowledgements

Parts of the training pipeline, University-1652 dataset code, and loss utilities are adapted from [Sample4Geo](https://github.com/Skyy93/Sample4Geo). The student backbones are loaded through [`timm`](https://github.com/huggingface/pytorch-image-models), and the CLIP teacher through [OpenCLIP](https://github.com/mlfoundations/open_clip). We thank the authors of these projects and datasets for making their work available.

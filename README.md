# S³Geo

Official PyTorch implementation of **S³Geo: Structure-Semantic Synergistic Learning for Cross-View Geo-Localization**, accepted at **ACM Multimedia 2026 (MM '26)** in Rio de Janeiro, Brazil.

> **Ziqian Mo, Hill Zhang, Haosheng Tan, Ling Li, and Jiaheng Wei**  
> *S³Geo: Structure-Semantic Synergistic Learning for Cross-View Geo-Localization.*  
> In *Proceedings of the 34th ACM International Conference on Multimedia (MM '26)*, 2026.  
> **DOI:** [10.1145/3767308.3836314](https://doi.org/10.1145/3767308.3836314)

## Overview

S³Geo is a **structure-semantic synergistic framework** for cross-view drone-satellite geo-localization.

The student encoder is a DINOv2 / DINOv3 Vision Transformer implemented with [`timm`](https://github.com/huggingface/pytorch-image-models). Training combines global retrieval supervision with structure-aware regional matching and semantic knowledge distillation.

The main components are:

- **Global InfoNCE loss** for query-gallery retrieval.
- **Identity classification loss** for discriminative representation learning.
- **Decoupled Query Pooling (DQP)** for learning complementary region-level features, including:
  - diversity regularization;
  - query-level InfoNCE;
  - optimal-transport-based alignment.
- **Semantic Knowledge Distillation (SKD)** from a frozen **CLIP** teacher, including:
  - point-wise feature distillation;
  - relation distillation.

The training and evaluation pipeline follows the University-1652 protocol commonly used in Sample4Geo-style codebases.

## Requirements

- Python 3.8+
- PyTorch
- CUDA-capable GPU recommended
- Datasets:
  - [University-1652](https://github.com/layumi/University1652-Baseline)
  - [SUES-200](https://github.com/Reza-Stu/SUES-200)

Install the required packages with:

```bash
pip install -r requirements.txt
```

## Released Model Weights

The trained S³Geo model weights are available on [Google Drive](https://drive.google.com/file/d/1J2suyYKnoUuLMV_XdgFCDWpTc8kz9ivs/view?usp=drive_link). Download the checkpoint and set `checkpoint_start` in the relevant evaluation script to its local path before running evaluation.

## Pretrained Backbone and Teacher Weights

Set `dino_pretrained` and `clip_pretrained` in the corresponding training or evaluation script.

### DINO Backbone

`dino_pretrained` supports the following options:

| Value | Source |
| --- | --- |
| `'hf'` | Hugging Face Hub via `timm` (default) |
| `'modelscope'` | ModelScope (`facebook/dinov3-vitl16-pretrain-lvd1689m`, converted to `timm` format) |
| `'/path/to/file.safetensors'` | Local checkpoint. Both `timm` keys and Facebook/Hugging Face-style keys are supported; the latter are converted once before use. |

### CLIP Teacher

`clip_pretrained` is used when `use_distillation=True`.

| Value | Source |
| --- | --- |
| `'openai'` | Official OpenAI checkpoint download (default) |
| `'hf'` | Hugging Face Hub via `open_clip` |
| `'/path/to/ViT-L-14-336px.pt'` | Local OpenAI CLIP checkpoint |

If Hugging Face access is slow or unavailable, you can use a mirror:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

Alternatively, use ModelScope or local weights for DINO, and the OpenAI checkpoint source or a local `.pt` file for CLIP.

Example using local checkpoints:

```python
dino_pretrained = "/path/to/vit_large_patch16_dinov3.safetensors"
clip_pretrained = "/path/to/ViT-L-14-336px.pt"
```

## Data Preparation

Update the dataset paths in each script to point to your local data.

A typical directory structure is:

```text
S3Geo/
├── data/
│   ├── University-Release/
│   │   ├── train/
│   │   │   ├── satellite/
│   │   │   └── drone/
│   │   └── test/
│   │       ├── query_drone/
│   │       ├── gallery_satellite/
│   │       ├── query_satellite/
│   │       └── gallery_drone/
│   └── SUES-200-512x512/
│       ├── train/
│       │   ├── 150/
│       │   ├── 200/
│       │   ├── 250/
│       │   └── 300/
│       └── test/
│           ├── 150/
│           ├── 200/
│           ├── 250/
│           └── 300/
├── s3geo/
├── train_university.py
├── train_sues200.py
├── eval_university.py
├── eval_sues200.py
└── eval_cross_region.py
```

Each SUES-200 altitude folder follows the corresponding satellite/drone or query/gallery organization used by the training and evaluation scripts.

A helper script for preparing the SUES-200 split is provided at:

```text
s3geo/dataset/SUES-200/split_datasets.py
```

## Training

Before training, edit the `Configuration` section in the corresponding script, including the GPU ID, batch size, dataset path, retrieval direction, and pretrained-weight settings.

### University-1652

For drone-to-satellite (`D2S`) or satellite-to-drone (`S2D`) training:

```bash
python train_university.py
```

### SUES-200

Set:

- `altitude` to one of `{150, 200, 250, 300}`;
- `dataset` to either `D2S` or `S2D`.

Then run:

```bash
python train_sues200.py
```

Training checkpoints are saved under:

```text
./checkpoints/<model_name>/<timestamp>/
```

## Evaluation

Set `checkpoint_start` to the path of a trained `.pth` checkpoint before evaluation.

### University-1652

```bash
python eval_university.py
```

### SUES-200

```bash
python eval_sues200.py
```

### Cross-Region Evaluation

To evaluate a University-1652-trained checkpoint directly on SUES-200:

```bash
python eval_cross_region.py
```

For cross-region evaluation, dataset-specific classifier layers are skipped when loading the checkpoint.

## Main Configuration Options

| Option | Description |
| --- | --- |
| `use_distillation` | Enable CLIP feature and relation distillation. |
| `distill_weight` | Weight of the point-wise feature distillation loss. |
| `relation_weight` | Weight of the relation distillation loss. |
| `use_decoupled_query` | Enable learnable queries over patch tokens for DQP. |
| `diversity_weight` | Weight of the DQP diversity regularization term. |
| `query_infonce_weight` | Weight of the query-level contrastive loss. |
| `dino_pretrained` | DINO checkpoint source: `'hf'`, `'modelscope'`, or a local path. |
| `clip_pretrained` | CLIP checkpoint source: `'openai'`, `'hf'`, or a local `.pt` file. |
| `img_size` | Input image size. For DINOv3 patch-16 models, use a size divisible by 16; the default setup uses `512`. |

## Citation

If you use this code or find S³Geo useful in your research, please cite:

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

Parts of the training pipeline, University-1652 dataset code, and several loss utilities are adapted from [Sample4Geo](https://github.com/Skyy93/Sample4Geo).

DINOv2 / DINOv3 backbones are loaded through [`timm`](https://github.com/huggingface/pytorch-image-models), and the CLIP teacher is loaded through [OpenCLIP](https://github.com/mlfoundations/open_clip).

We thank the authors of these projects and datasets for making their work publicly available.

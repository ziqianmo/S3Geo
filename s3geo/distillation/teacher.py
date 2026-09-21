import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_clip_checkpoint(model_name: str, pretrained: str) -> str:
    """
    Resolve CLIP weights.

    pretrained:
        'openai' — official OpenAI CDN (Azure), not Hugging Face
        'hf'     — Hugging Face Hub via open_clip
        path     — local OpenAI .pt / .bin / .safetensors
    """
    import os

    spec = os.path.expanduser((pretrained or 'openai').strip())
    key = spec.lower()

    if key in ('openai',):
        from open_clip.pretrained import download_pretrained, get_pretrained_cfg

        cfg = get_pretrained_cfg(model_name, 'openai')
        if not cfg:
            raise ValueError(f"open_clip has no openai tag for {model_name!r}")
        path = download_pretrained(cfg, prefer_hf_hub=False)
        print(f"CLIP weights: OpenAI CDN  ({path})")
        return path

    if key in ('hf', 'huggingface'):
        print(f"CLIP weights: Hugging Face via open_clip  ({model_name}, openai)")
        return 'openai'

    if os.path.isfile(spec):
        print(f"CLIP weights: local file  ({spec})")
        return spec

    raise FileNotFoundError(
        f"clip_pretrained={pretrained!r} must be 'openai', 'hf', "
        f"or a path to an existing weight file"
    )


class CLIPTeacher(nn.Module):
    """
    Frozen CLIP visual encoder used as teacher for feature-level distillation.

    Accepts images in the student (DINO) normalization and internally converts them
    to CLIP normalization before extracting features.
    """

    # CLIP normalization constants
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)

    def __init__(
        self,
        model_name: str = 'ViT-L-14-336',
        pretrained: str = 'openai',
        clip_image_size: int = 336,
        dino_mean: tuple = (0.485, 0.456, 0.406),
        dino_std:  tuple = (0.229, 0.224, 0.225),
    ):
        """
        Args:
            model_name:      open_clip model name, e.g. 'ViT-L-14-336', 'ViT-L-14'.
            pretrained:      'openai' (OpenAI CDN), 'hf' (Hugging Face), or a local path.
            clip_image_size: Spatial resolution expected by this CLIP model
                             (224 for ViT-L-14, 336 for ViT-L-14-336).
            dino_mean:       Mean used by the student (DINO) normalisation.
            dino_std:        Std used by the student (DINO) normalisation.
        """
        super().__init__()

        import open_clip

        checkpoint = resolve_clip_checkpoint(model_name, pretrained)
        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=checkpoint, weights_only=False
        )

        self.model = clip_model
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        self.clip_image_size = clip_image_size

        # Probe output dimensionality
        with torch.no_grad():
            dummy = torch.zeros(1, 3, clip_image_size, clip_image_size)
            self._output_dim = self.model.encode_image(dummy).shape[-1]

        # Normalization buffers (no gradient tracking)
        self.register_buffer(
            'dino_mean',
            torch.tensor(dino_mean, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            'dino_std',
            torch.tensor(dino_std, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            'clip_mean',
            torch.tensor(self.CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            'clip_std',
            torch.tensor(self.CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def renormalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert a batch of images from student (DINO) normalisation to CLIP normalisation.

        Steps:
          1. Undo DINO normalisation  → pixel values in [0, 1]
          2. Bicubic resize to clip_image_size × clip_image_size
          3. Apply CLIP normalisation
        """
        x = x.float()
        x = x * self.dino_std + self.dino_mean     # → [0, 1]
        x = x.clamp(0.0, 1.0)
        x = F.interpolate(
            x, size=(self.clip_image_size, self.clip_image_size),
            mode='bicubic', align_corners=False,
        )
        x = (x - self.clip_mean) / self.clip_std
        return x

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] images in student (DINO) normalisation.
        Returns:
            features: [B, output_dim] L2-normalised CLIP features.
        """
        x = self.renormalize(x)
        features = self.model.encode_image(x)
        return F.normalize(features.float(), dim=-1)

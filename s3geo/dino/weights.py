import os
import re
import urllib.request

import torch
import timm
from safetensors.torch import load_file, save_file


MODELSCOPE_DINO = {
    'vit_large_patch16_dinov3.lvd1689m': {
        'repo': 'facebook/dinov3-vitl16-pretrain-lvd1689m',
        'filename': 'model.safetensors',
    },
}

CACHE_DIR = os.path.expanduser('~/.cache/s3geo/dino')


def create_dino_backbone(model_name: str, dino_pretrained: str = 'hf'):
    """
    Load a timm DINO backbone.

    dino_pretrained:
        'hf' / 'huggingface' / 'timm'  — download via timm (Hugging Face Hub)
        'modelscope' / 'ms'            — download facebook weights from ModelScope, convert
        path to a local .safetensors / .bin / .pth
    """
    spec = os.path.expanduser((dino_pretrained or 'hf').strip())
    key = spec.lower()

    if key in ('hf', 'huggingface', 'timm', ''):
        print(f"DINO weights: Hugging Face via timm  ({model_name})")
        return timm.create_model(model_name, pretrained=True, num_classes=0)

    if key in ('modelscope', 'ms'):
        ckpt = _modelscope_timm_checkpoint(model_name)
        print(f"DINO weights: ModelScope → {ckpt}")
        return timm.create_model(
            model_name, pretrained=False, num_classes=0, checkpoint_path=ckpt
        )

    if os.path.isfile(spec):
        ckpt = ensure_timm_checkpoint(spec, model_name)
        print(f"DINO weights: local file  ({ckpt})")
        return timm.create_model(
            model_name, pretrained=False, num_classes=0, checkpoint_path=ckpt
        )

    raise FileNotFoundError(
        f"dino_pretrained={dino_pretrained!r} must be 'hf', 'modelscope', "
        f"or a path to an existing weight file"
    )


def ensure_timm_checkpoint(path: str, model_name: str) -> str:
    """Return a timm-layout checkpoint, converting facebook/HF keys if needed."""
    sd = _load_state_dict(path)
    if any(k.startswith('blocks.') for k in sd):
        return path
    if any(k.startswith('embeddings.') or k.startswith('layer.') for k in sd):
        dst = os.path.join(
            CACHE_DIR,
            f"{model_name}.from_hf.timm.safetensors",
        )
        if os.path.isfile(dst):
            return dst
        converted = convert_hf_dinov3_to_timm(sd)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        save_file(converted, dst)
        print(f"Converted facebook/HF DINOv3 keys → timm: {dst}")
        return dst
    raise RuntimeError(
        f"Unrecognised DINO checkpoint layout in {path}. "
        "Expected timm keys (blocks.*) or facebook/HF keys (embeddings.*, layer.*)."
    )


def convert_hf_dinov3_to_timm(sd: dict) -> dict:
    out = {
        'cls_token': sd['embeddings.cls_token'],
        'reg_token': sd['embeddings.register_tokens'],
        'patch_embed.proj.weight': sd['embeddings.patch_embeddings.weight'],
        'patch_embed.proj.bias': sd['embeddings.patch_embeddings.bias'],
        'norm.weight': sd['norm.weight'],
        'norm.bias': sd['norm.bias'],
    }
    layer_ids = sorted({int(m.group(1)) for k in sd if (m := re.match(r'layer\.(\d+)\.', k))})
    for i in layer_ids:
        src = f'layer.{i}'
        dst = f'blocks.{i}'
        q = sd[f'{src}.attention.q_proj.weight']
        k = sd[f'{src}.attention.k_proj.weight']
        v = sd[f'{src}.attention.v_proj.weight']
        out[f'{dst}.attn.qkv.weight'] = torch.cat([q, k, v], dim=0)
        out[f'{dst}.attn.proj.weight'] = sd[f'{src}.attention.o_proj.weight']
        out[f'{dst}.attn.proj.bias'] = sd[f'{src}.attention.o_proj.bias']
        out[f'{dst}.gamma_1'] = sd[f'{src}.layer_scale1.lambda1']
        out[f'{dst}.gamma_2'] = sd[f'{src}.layer_scale2.lambda1']
        out[f'{dst}.mlp.fc1.weight'] = sd[f'{src}.mlp.up_proj.weight']
        out[f'{dst}.mlp.fc1.bias'] = sd[f'{src}.mlp.up_proj.bias']
        out[f'{dst}.mlp.fc2.weight'] = sd[f'{src}.mlp.down_proj.weight']
        out[f'{dst}.mlp.fc2.bias'] = sd[f'{src}.mlp.down_proj.bias']
        out[f'{dst}.norm1.weight'] = sd[f'{src}.norm1.weight']
        out[f'{dst}.norm1.bias'] = sd[f'{src}.norm1.bias']
        out[f'{dst}.norm2.weight'] = sd[f'{src}.norm2.weight']
        out[f'{dst}.norm2.bias'] = sd[f'{src}.norm2.bias']
    return out


def _modelscope_timm_checkpoint(model_name: str) -> str:
    if model_name not in MODELSCOPE_DINO:
        raise ValueError(
            f"No ModelScope mapping for {model_name!r}. "
            f"Supported: {sorted(MODELSCOPE_DINO)}"
        )
    converted = os.path.join(CACHE_DIR, f"{model_name}.timm.safetensors")
    if os.path.isfile(converted):
        return converted

    meta = MODELSCOPE_DINO[model_name]
    raw = os.path.join(CACHE_DIR, meta['filename'])
    if not os.path.isfile(raw):
        url = (
            f"https://www.modelscope.cn/models/{meta['repo']}"
            f"/resolve/master/{meta['filename']}"
        )
        print(f"Downloading DINOv3 from ModelScope:\n  {url}")
        _download(url, raw)

    converted_path = ensure_timm_checkpoint(raw, model_name)
    return converted_path


def _load_state_dict(path: str) -> dict:
    if path.endswith('.safetensors'):
        return load_file(path)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        return ckpt['state_dict']
    if isinstance(ckpt, dict):
        return ckpt
    raise RuntimeError(f"Cannot read state dict from {path}")


def _download(url: str, dst: str, timeout: int = 60) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.part'
    request = urllib.request.Request(url, headers={'User-Agent': 's3geo'})
    with urllib.request.urlopen(request, timeout=timeout) as src, open(tmp, 'wb') as out:
        total = int(src.headers.get('Content-Length') or 0)
        done = 0
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = 100.0 * done / total
                print(f"\r  {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end='', flush=True)
        if total:
            print()
    os.replace(tmp, dst)

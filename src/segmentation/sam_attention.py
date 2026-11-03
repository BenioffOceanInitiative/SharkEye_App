"""Run SAM's global attention one head at a time, which needs far less memory.

A global block in SAM's ViT image encoder builds a [12, 4096, 4096] attention tensor: 805 MB
in fp32, with several alive at once for the relative-position sum and softmax. Heads are
independent, so computing them in turn holds 67 MB at a time and gives the same result.

Used by the Python app at runtime and by flutter_migration/export_models.py for the ONNX
encoder, so both run the same computation.

Measured on an M2:
  ONNX Runtime CPU: encoder peak 3.8 GB -> 1.5 GB, embedding identical (maximum difference 0).
  PyTorch MPS, fp16: standalone SAM peak 3.4 GB -> 2.3 GB, same mask, same speed.
"""
import torch
from segment_anything.modeling import image_encoder

_stock_forward = image_encoder.Attention.forward


def _forward_one_head_at_a_time(self, x):
    B, H, W, _ = x.shape
    if H * W <= 1024:  # windowed blocks (14x14) are already small
        return _stock_forward(self, x)
    qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
    heads = []
    for i in range(B * self.num_heads):
        qi, ki, vi = q[i : i + 1], k[i : i + 1], v[i : i + 1]
        attn = (qi * self.scale) @ ki.transpose(-2, -1)
        if self.use_rel_pos:
            attn = image_encoder.add_decomposed_rel_pos(
                attn, qi, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W)
            )
        heads.append(attn.softmax(dim=-1) @ vi)
    y = torch.cat(heads, 0).view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
    return self.proj(y)


def use_low_memory_attention() -> None:
    """Patch SAM's Attention class. Safe to call more than once."""
    image_encoder.Attention.forward = _forward_one_head_at_a_time

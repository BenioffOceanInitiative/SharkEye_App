"""Export SharkEye's YOLO + SAM weights to the ONNX files the Flutter/C++ core loads.

Run from the repo root with the ocean venv:  ocean/bin/python flutter_migration/export_models.py
Pass --encoder-only to rebuild just the SAM encoder, --out DIR to write somewhere else.
"""
import argparse
import shutil
import warnings
from pathlib import Path

import torch
from segment_anything import sam_model_registry
from segment_anything.modeling import image_encoder
from segment_anything.utils.onnx import SamOnnxModel
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=Path("flutter_migration/models"))
parser.add_argument("--encoder-only", action="store_true")
args = parser.parse_args()

OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

_stock_attention = image_encoder.Attention.forward


def _attention_one_head_at_a_time(self, x):
    """SAM's attention, computing the global blocks' heads one after another.

    A global block builds a [12, 4096, 4096] attention tensor: 805 MB, with several alive at once
    for the relative-position sum and softmax. That alone exceeds the memory limit of a 4 GB iPad.
    Heads are independent, so running them in turn holds 67 MB at a time and gives the same
    result. Measured on an M2 with ONNX Runtime: encoder peak 3.8 GB -> 1.5 GB, same embedding
    (maximum difference 0), same speed. Windowed blocks are small and stay on the stock path.
    """
    B, H, W, _ = x.shape
    if H * W <= 1024:
        return _stock_attention(self, x)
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


image_encoder.Attention.forward = _attention_one_head_at_a_time

if not args.encoder_only:
    # YOLO with NMS baked in -> output [1, 300, 6] (x1, y1, x2, y2, score, class), letterboxed 640.
    yolo_src = Path("model_weights/runs-detect-train-weights-best.pt")
    onnx_path = YOLO(str(yolo_src)).export(format="onnx", imgsz=640, nms=True, simplify=True)
    shutil.move(onnx_path, OUT / "yolo.onnx")

sam = sam_model_registry["vit_b"](checkpoint="model_weights/sam_vit_b_01ec64.pth").eval()

# SAM image encoder: [1, 3, 1024, 1024] normalized+padded -> [1, 256, 64, 64].
torch.onnx.export(sam.image_encoder, torch.randn(1, 3, 1024, 1024), OUT / "sam_vit_b_encoder.onnx",
                  input_names=["image"], output_names=["image_embeddings"], opset_version=17,
                  dynamo=False)

if not args.encoder_only:
    # SAM prompt/mask decoder (Meta's SamOnnxModel), single best mask at original resolution.
    dec = SamOnnxModel(sam, return_single_mask=True)
    dummy = {
        "image_embeddings": torch.randn(1, 256, 64, 64),
        "point_coords": torch.randint(0, 1024, (1, 2, 2), dtype=torch.float),
        "point_labels": torch.tensor([[2.0, 3.0]]),
        "mask_input": torch.zeros(1, 1, 256, 256),
        "has_mask_input": torch.tensor([0.0]),
        "orig_im_size": torch.tensor([1512.0, 2688.0]),
    }
    torch.onnx.export(dec, tuple(dummy.values()), OUT / "sam_vit_b_decoder.onnx",
                      input_names=list(dummy), output_names=["masks", "iou_predictions", "low_res_masks"],
                      dynamic_axes={"point_coords": {1: "num_points"}, "point_labels": {1: "num_points"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)

for f in sorted(OUT.iterdir()):
    print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")

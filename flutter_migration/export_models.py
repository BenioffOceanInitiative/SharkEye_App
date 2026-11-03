"""Export SharkEye's YOLO + SAM weights to the ONNX files the Flutter/C++ core loads.

Run from the repo root with the ocean venv:  ocean/bin/python flutter_migration/export_models.py
Pass --encoder-only to rebuild just the SAM encoder, --out DIR to write somewhere else.
"""
import argparse
import shutil
import sys
import warnings
from pathlib import Path

import torch
from segment_anything import sam_model_registry
from segment_anything.utils.onnx import SamOnnxModel
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from segmentation.sam_attention import use_low_memory_attention

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=Path("flutter_migration/models"))
parser.add_argument("--encoder-only", action="store_true")
args = parser.parse_args()

OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

use_low_memory_attention()  # the encoder must fit a 4 GB iPad; see sam_attention.py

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

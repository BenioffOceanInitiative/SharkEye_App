"""Startup check for the Apple GPU (MPS): run a tiny workload, exit 0 if it is sane.

Runs in a short-lived child process (see ``device_select.run_mps_probe``) because an
MPS failure on some macOS versions is a native crash that would otherwise take the
whole app down. The ops are the ones YOLO and SAM lean on: conv, batch norm, SiLU,
max pool, nearest/bilinear resize, concat, layer norm, GELU, matmul attention,
scaled-dot-product attention, softmax and torchvision NMS. Results are compared with
the CPU, so a GPU that runs but computes garbage also fails.

Exit codes: 0 passed, 1 error, 2 MPS not available, 3 wrong results; a crash
shows up as a negative return code (signal) in the parent.
"""

import faulthandler
import os
import sys
import time

SIMULATE_ENV = "SHARKEYE_MPS_PROBE_SIMULATE"


def _fail(code, msg):
    print(f"MPS_PROBE_FAIL: {msg}", flush=True)
    return code


def _workload(torch, F, d, inputs):
    x, w, rm, rv, gamma, beta, boxes, scores = (t.to(d) for t in inputs)
    y = F.conv2d(x, w, padding=1, stride=2)                    # 1x8x32x32
    y = F.silu(F.batch_norm(y, rm, rv, gamma, beta, training=False))
    y = torch.cat([y, F.max_pool2d(y, 5, 1, 2)], 1)            # 1x16x32x32
    up = F.interpolate(y, scale_factor=2, mode="nearest")      # YOLO neck
    z = F.interpolate(up, size=(24, 24), mode="bilinear", align_corners=False)  # SAM masks
    t = F.layer_norm(z.flatten(2).transpose(1, 2), (16,))      # 1x576x16 tokens
    attn = torch.softmax(t @ t.transpose(1, 2) / 4.0, dim=-1) @ t
    sdpa = F.scaled_dot_product_attention(t[:, None], t[:, None], t[:, None])
    out = F.gelu(attn + sdpa[:, 0])
    from torchvision.ops import nms
    keep = nms(boxes, scores, 0.5)
    stats = torch.stack([y.sum(), up.mean(), z.abs().sum(), out.sum(), torch.sigmoid(out).mean()])
    return stats.cpu(), keep.cpu()


def main():
    faulthandler.enable(all_threads=True)  # a native crash prints its stack to stderr
    simulate = os.environ.get(SIMULATE_ENV, "").strip().lower()
    if simulate == "crash":
        os.abort()
    if simulate == "hang":
        time.sleep(3600)
    if simulate == "error":
        return _fail(1, "simulated error")

    t0 = time.perf_counter()
    import torch
    import torch.nn.functional as F
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return _fail(2, "MPS not available")
    torch.manual_seed(0)
    inputs = (
        torch.randn(1, 3, 64, 64), torch.randn(8, 3, 3, 3) * 0.2,
        torch.randn(8) * 0.1, torch.rand(8) + 0.5, torch.rand(8) + 0.5, torch.randn(8) * 0.1,
        torch.tensor([[0., 0., 10., 10.], [1., 1., 11., 11.], [20., 20., 30., 30.]]),
        torch.tensor([0.9, 0.8, 0.7]),
    )
    try:
        ref_stats, ref_keep = _workload(torch, F, "cpu", inputs)
        stats, keep = _workload(torch, F, torch.device("mps"), inputs)
        torch.mps.synchronize()
    except Exception as e:  # noqa: BLE001 - any failure means "do not use MPS"
        return _fail(1, f"{type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}")
    tol = 1e-2 * max(1.0, float(ref_stats.abs().max()))
    if simulate == "wrong" or not torch.allclose(stats, ref_stats, rtol=1e-2, atol=tol) \
            or keep.tolist() != ref_keep.tolist():
        return _fail(3, f"wrong results (mps {stats.tolist()} vs cpu {ref_stats.tolist()})")
    print(f"MPS_PROBE_OK torch {torch.__version__} in {time.perf_counter() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

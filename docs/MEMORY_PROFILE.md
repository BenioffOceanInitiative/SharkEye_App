# Memory profile

How much RAM SharkEye uses while processing video, what each byte is, what was
changed to bring it down, and how to re-measure. Numbers are from the
`memory-optimizations` branch (commit `036d0a3`, 2026-10-12).

## Headline

| | Before | After |
|---|---|---|
| Peak physical footprint | **11.3 GB** | **3.6 GB** |
| During the detection loop | 6 → 11 GB, growing ~120 MB/s | 2.5 → 2.9 GB, flat |
| Review screen, idle | 1.46 GB | 1.08 GB |
| Swap used on a 16 GB machine | 5.7 GB | none |
| Segmentation stage | 20.6 s | 14.2 s |
| Background export (shark_frames + zip) | 13.2 s | 0.3 s |
| Total wall clock | 73 s | 68 s |

Tracks, detection counts, confidences and SAM lengths were identical between the
two runs. Output files are the same (1080p clips and JPEGs, same labels); only the
training zip changed, from full-resolution frames to the same 1080p frames the
`shark_frames/` export already wrote (297 MB → 171 MB for this clip).

## Test setup

- **Machine:** MacBook Air, Apple M2, 16 GB unified memory, macOS 26 (Darwin 25.5).
  Python 3.12, torch 2.13.0 (MPS), ultralytics 8.4.90, `sam_vit_b`.
- **Video:** `sample_data/example_footage.mp4` concatenated ten times with
  `ffmpeg -f concat -c copy`: 2688×1512, ~60 fps, 3330 frames, 54 s. A shark is on
  screen the entire time, which is the worst case for the tracker: 10 tracks,
  581 detection frames, 661 sampled frames (keyframe sampling on).
- **Driver:** `src/headless_review_harness.py` (the real GUI under
  `QT_QPA_PLATFORM=offscreen`, full pipeline parity, ends on the Review screen).
- **Sampler:** `src/profile_memory.py` — records resident size (`psutil`) and
  **macOS physical footprint** (`top -stats mem`) every second and dumps a
  `footprint(1)` category breakdown at every new peak and once on the idle Review
  screen. Footprint is the number that matters: Metal buffers used by PyTorch MPS
  do **not** appear in resident size (RSS was ~1.3 GB while footprint was 11 GB).

## Timeline (physical footprint, MB)

| Phase | Before | After |
|---|---|---|
| Qt app booted, no models | 348 | 342 |
| YOLO + SAM loaded and warmed up | 4 697 | 2 507 |
| Detection loop, 20 s in | 5 951 | 2 570 |
| Detection loop, 40 s in | 8 551 | 2 743 |
| Detection loop end | 11 264 | 2 901 |
| Segmentation (10 tracks) | 11 264 | 3 528 |
| Background export | 11 264 | 2 850 |
| Review screen, 30 s idle | 1 462 | 1 078 |

## Where the bytes were

`footprint` breakdown at the baseline peak (57 s):

| Category | Size | What it was |
|---|---|---|
| `MALLOC_LARGE` | 6 674 MB | numpy frames held by the tracker: 10 tracks × ~58 raw 2688×1512 frames × 12.2 MB. `CustomTracker` kept a `deque(maxlen=100)` of **raw full-resolution frames per track** until the end-of-video export. At 5.3K (67 MB/frame) the same run would need ~27 GB. |
| `IOAccelerator (graphics)` | 3 762 MB | PyTorch's MPS allocator: YOLO + SAM fp32 weights and every activation block it ever allocated, cached for the whole session. |
| `MALLOC_SMALL` + rest | ~500 MB | Python, Qt, OpenCV, PyAV. |

At the optimized peak (75 s, during segmentation):

| Category | Size |
|---|---|
| `IOAccelerator (graphics)` | 2 525 MB |
| `MALLOC_LARGE` | 439 MB (best/longest full-res frame per track, decoder buffers in flight) |
| `MALLOC_SMALL` | 418 MB |

The ~2.5 GB of graphics memory is PyTorch's MPS driver pool; `torch.mps.empty_cache()`
returns cached blocks but the driver keeps a large residency regardless. That is the
floor for a PyTorch-on-MPS build and the main reason a native iPad port needs CoreML.

## What was changed and what each change measured

1. **Per-track frame history is JPEG-encoded off-thread as frames arrive**
   (`tracking.AsyncFrameEncoder`). Every consumer of that history — the clip encoder,
   the `shark_frames/` JPGs, the training zip — already wrote frames downscaled to
   ≤1080p, so a track now stores ~0.3 MB of JPEG bytes per detection frame instead of
   a 12–67 MB raw frame. The queue is bounded (8 frames) so a detection burst cannot
   rebuild the hoard. Encoding runs on its own thread; the YOLO step measured
   42.8 ms/frame alone, 44.0 ms/frame with the encoder running, 45.1 ms/frame alone
   again (noise). The export stage shrank from 13.2 s to 0.3 s because the JPEGs are
   written as bytes instead of re-encoded. The headless CLI and the batch path, which
   never export, keep no history at all (`retain_frames=False`).
2. **SAM image encoder in fp16** on MPS/CUDA (`SHARKEYE_SAM_FP16=0` to disable).
   Standalone benchmark on one 2688×1512 frame: 1.61 s → 1.33 s per segmentation,
   peak activation memory 2.3 GB → 1.0 GB, resident weights −270 MB, mask IoU vs fp32
   0.9997 (3435 px vs 3436 px). The prompt encoder and mask decoder stay fp32.
3. **YOLO fp16 was tested and not enabled.** ultralytics `quantize=16` on MPS:
   42.8 → 44.1 ms/frame, driver memory 1194 → 1290 MB, max box delta 1.9 px. No gain.
4. **`empty_torch_cache()`** after each model warm-up, after the detection loop (YOLO's
   ~1 GB of cached activations are idle during segmentation) and after each
   segmentation pass. Re-growing the cache costs milliseconds.
5. **Live preview downscales before drawing boxes** instead of copying the full-res
   frame first (one fewer 12–67 MB copy per detection frame).
6. **Review `FramePlayer` reads the `shark_frames/` JPEG sidecar** and decodes on
   access instead of decoding the whole clip into raw arrays. For a 59-frame 1080p
   clip: load 125 ms → 29 ms, memory 372 MB → 20 MB, paint 2.9 → 7.5 ms per frame
   (the playback tick is 100 ms). Falls back to MP4 decode when the sidecar is
   missing or its frame count disagrees with the clip.

## Rules that keep it this way

- **Never hold raw frames per track.** `track['frames']` holds JPEG bytes
  (`ndim == 1`); exporters must accept bytes and `cv2.imdecode` them. Only
  `best_frame` / `longest_frame` are raw, and only one of each per track.
- Anything that needs a full-resolution frame later should record the frame index
  and re-decode, not keep the array.
- Shrink before you draw or convert for display; never copy a source frame to annotate it.
- After a model phase ends, call `empty_torch_cache()`; never call it per frame.
- Keep clips, `shark_frames/` JPGs and training frames at ≤1080p
  (`UPLOAD_IMAGE_MAX_W/H`). The detector runs at 640 input; nothing downstream needs more.

## Native pipeline on iPad (`qt_app/core`, used by the Flutter and Qt apps)

Everything above describes the Python app. iPads run the C++ pipeline with ONNX Runtime, which
has its own memory profile. Numbers are from 2026-11-03.

**Test device:** iPad Pro 12.9" 3rd gen (iPad8,5, A12X, 4 GB, iOS 18.5), Flutter profile build.
Footprint plus available memory comes to about 3,005 MB, and every crash report put the app at
2,956–3,006 MB when it was killed. About 900 MB of RAM is wired, so the
`increased-memory-limit` entitlement has little left to give on this device. Budget against
3 GB, not the 6–11 GB estimated for newer iPads.

| Peak physical footprint | Before | After |
|---|---|---|
| iPad, 5.4 s 2688×1512 sample, 1 track | killed at ~3,006 MB (6 of 6 runs) | **1,143 MB**, 22.8 s |
| iPad, 54 s 5472×3078 HEVC stress clip, 10 tracks | not attempted | **1,689 MB**, 288 s |
| M2 Mac CLI, same sample | 3,994 MB | 815 MB |
| M2 Mac CLI, 54 s 5312×2988 HEVC stress clip, 10 tracks | 7,699 MB | 1,312 MB |

The stress clips are the sample repeated and upscaled, not real drone footage. On the Mac, the
CSV, `frames/`, `bounding_boxes/` and `shark_frames/` are byte-identical to the old pipeline at
both resolutions. Masks are identical at 2.7K; at 5.3K, 1 of 10 mask JPEGs differs by 302 of
15.8M pixels with no change in length, from turning the encoder's graph optimizer off. The
iPad's sample-clip CSV and mask are byte-identical to the Mac's.

**Why it crashed:** detection was fine; the SAM encoder was not. A ViT-B global attention block
builds a `[12, 4096, 4096]` float tensor (805 MB), with several alive at once, so the encoder
alone peaked at ~3.8 GB. It reached ~7.7 GB by the second track, most likely because ONNX
Runtime's memory pattern allocates a new block while the first run's arena is still held.

| Change | Where | M2, 5.3K, 10 tracks |
|---|---|---|
| Stock | | 7,699 MB |
| Export attention one head at a time (same weights, embedding identical) | `flutter_migration/export_models.py` | 3,099 MB |
| Encoder session: no graph optimization, no memory pattern | `SamSegmenter::Load` | 1,352 MB |
| YOLO unloaded before SAM, SAM loaded only for segmentation | `Pipeline::Run` | 1,314 MB, and detection ~960 → ~510 MB |
| Re-decode best frames by index; release the decoder during SAM | `Pipeline::Run`, `FrameSource::ReleaseDecoder` | 1,312 MB, and ~1 GB of pixel buffers → 61 MB |

**macOS hides pixel buffers.** `phys_footprint` shows nothing for IOSurface there: `footprint`
attributes 0 B while `vmmap -summary` shows them mapped. Check `vmmap` when changing how frames
are held, and don't read the last row's small change as a small saving.

**Surviving low memory.** The CSV and `shark_frames/` are written before SAM and the CSV is
rewritten after each track, so a kill keeps the run. Before loading SAM and before each track,
the pipeline compares `os_proc_available_memory()` with what SAM needs; if it won't fit, the
track keeps its box length and the completion popup says so. Box lengths differ from SAM lengths
(11.75 ft against 9.59 ft on the sample), so this must never pass silently.

**Rules for the native pipeline**

- Don't store a `Frame` per track. Holding one pins 16–64 MB of decoder memory; keep the index.
- Keep YOLO and SAM from being loaded together.
- Keep a re-exported encoder on devices. The stock one still exceeds the iPad's limit, and the
  memory check cannot tell the two apart. After `export_models.py --encoder-only`, copy
  `sam_vit_b_encoder.onnx` to **On My iPad › Sharkeye › models**.
- Run more than one track when measuring. The peak on the sample clip understates long runs,
  because memory jumps on the second SAM run.

**Measuring:** every `[mem]` log line has footprint, lifetime peak and available memory. Launch
with `xcrun devicectl device process launch --console --environment-variables
'{"OS_ACTIVITY_DT_MODE":"enable"}' org.bosl.sharkeye` to see them. Crash evidence is in the device's
`JetsamEvent-*.ips` files (`devicectl device info files --domain-type systemCrashLogs`).

**Not yet covered:** fixes to the Review screen (Flutter never disposes `ui.Image`s and decodes
masks and stills at full resolution), real 5.3K footage, and multi-video batches on the iPad.
On the Mac, four videos in a row level off at about 1.09 GB, because memory SAM used isn't
returned to the system after unloading. YOLO reloads between videos (about 3 s on the A12X,
judging by its startup load).

Storage: one 54 s clip at 2688×1512 writes ~215 MB of results.

## How to reproduce

```bash
source ocean/bin/activate
# optional: make a longer clip from the sample
for i in $(seq 10); do echo "file '$PWD/sample_data/example_footage.mp4'"; done > /tmp/c.txt
ffmpeg -f concat -safe 0 -i /tmp/c.txt -c copy /tmp/example_x10.mp4
python src/profile_memory.py --video /tmp/example_x10.mp4 --out /tmp/memprofile
```

`profile_memory.py` prints the per-phase table and the peak, writes `mem.csv`,
`harness.log` and the `footprint_*.txt` breakdowns to `--out`. It is macOS-only
(`top`, `footprint`). The harness writes a normal experiment under `results/`;
delete it afterwards if you do not want it in Previous Experiments. The video's
resolution must be valid for the selected drone profile (default "Air 2S") or the
app cancels the run.

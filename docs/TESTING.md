# Testing report

Everything here was measured in a Linux container: real photos, the app's own WebGL shaders (`eval/enhance.mjs`) and the shipped detector weights. **No iPhone was available, so nothing below was measured on one.** Speed is covered in [PERFORMANCE.md](PERFORMANCE.md).

## Which picture should the detector see?

**Result: remove haze first, at automatic strength. That is the app's default.**

- A: original
- B: haze removed only
- C: fully enhanced (haze removal, adaptive contrast, gamma, saturation, sharpening)
- "auto" is the strength the app picks; "50" is a fixed 50%

1,298 labelled fog and rain photos, 11,538 objects, 640 px input, confidence 0.35, IoU 0.5. The F1 change comes with a 95% interval from a paired bootstrap over images.

| Model | Input | Precision | Recall | Missed | F1 | False boxes per photo | F1 change |
|---|---|---|---|---|---|---|---|
| YOLOX-Nano | A original | 0.810 | 0.409 | 59.1% | 0.544 | 0.85 | |
| | **B auto** | 0.804 | 0.457 | 54.3% | 0.583 | 0.99 | **+0.039** [+0.033, +0.045] |
| | B 50 | 0.805 | 0.439 | 56.1% | 0.568 | 0.94 | +0.024 [+0.020, +0.029] |
| | C auto | 0.800 | 0.459 | 54.1% | 0.584 | 1.02 | +0.040 [+0.033, +0.046] |
| | C 50 | 0.802 | 0.448 | 55.2% | 0.575 | 0.99 | +0.031 [+0.026, +0.036] |
| | AOD-Net | 0.797 | 0.425 | 57.5% | 0.555 | 0.96 | +0.011 [+0.004, +0.017] |
| YOLOX-Tiny | A original | 0.818 | 0.484 | 51.6% | 0.608 | 0.96 | |
| | **B auto** | 0.813 | 0.524 | 47.6% | 0.637 | 1.07 | **+0.029** [+0.024, +0.035] |
| | B 50 | 0.812 | 0.509 | 49.1% | 0.626 | 1.04 | +0.018 [+0.014, +0.022] |
| | C auto | 0.801 | 0.523 | 47.7% | 0.633 | 1.16 | +0.025 [+0.019, +0.031] |
| | C 50 | 0.804 | 0.515 | 48.5% | 0.628 | 1.12 | +0.020 [+0.015, +0.026] |
| | AOD-Net | 0.811 | 0.492 | 50.8% | 0.612 | 1.02 | +0.004 [-0.002, +0.011] |

B and C find about the same number of objects. B was chosen because it raises fewer false boxes and skips the extra processing.

**Even with haze removed, roughly half of the labelled objects are still missed**, mostly small, distant or heavily veiled ones. This is why the app says it must not be relied on.

### mAP by dataset

| Dataset | Photos | Nano A → B → C | Tiny A → B → C |
|---|---|---|---|
| Foggy Driving | 101 | .124 → .136 → .151 | .190 → .202 → .211 |
| DAWN fog | 300 | .201 → .240 → .234 | .253 → .288 → .279 |
| RTTS sample | 697 | .239 → .253 → .258 | .271 → .285 → .286 |
| DAWN rain | 200 | .296 → .304 → .306 | .335 → .329 → .335 |

mAP@[.5:.95], B and C at automatic strength. Rain is the weak case: Tiny gained recall there, but its mAP fell slightly.

### Does it hurt when there is no fog?

No measurable change. On 400 random COCO val2017 photos containing road vehicles, B auto changed F1 by +0.001 [-0.001, +0.003] with Nano and by 0.000 [-0.002, +0.001] with Tiny.

### Subsets

| Subset | Nano, B auto | Tiny, B auto |
|---|---|---|
| Dense fog (Foggy Driving, 21 photos, 53 objects) | +0.077 [+0.007, +0.163] | -0.010 [-0.047, +0.046] |
| Dark photos (40 photos, 265 objects) | 0.000 [0.000, 0.000] | -0.003 [-0.009, 0.000] |

Both are too small to settle anything. On dark photos the automatic mode mostly does nothing, so **night fog is effectively unimproved**.

Full numbers: `eval/results/`.

## Detector choice

Foggy Driving, 101 photos, native runtime on one CPU thread. Times are only useful relative to each other.

| Model | mAP | mAP50 | Precision | Recall | False boxes per photo | ms |
|---|---|---|---|---|---|---|
| RF-DETR-nano | .283 | .433 | .691 | .501 | 1.73 | 343 |
| D-FINE-nano 640 | .233 | .381 | .488 | .560 | 4.55 | 132 |
| YOLOX-S 640 | .228 | .373 | .762 | .468 | 1.13 | 171 |
| **YOLOX-Tiny 640** (WebGPU) | .190 | .309 | .744 | .454 | 1.21 | 112 |
| **YOLOX-Nano 640** (WebAssembly) | .124 | .234 | .718 | .387 | 1.18 | 34 |
| NanoDet | .085 | .158 | .708 | .304 | 0.97 | 41 |
| EfficientDet-Lite0 (MediaPipe) | .080 | .142 | .740 | .203 | 0.55 | 42 |

YOLOX rows use camera-shaped input at that long side. All models were scored at confidence 0.35; D-FINE is calibrated differently and does better at 0.5 (precision .705, recall .465).

## Image quality

| | PSNR (dB) | SSIM | NIQE (lower is better) |
|---|---|---|---|
| Hazy input | 15.97 | .816 | 4.24 |
| B auto | 20.96 | **.908** | 4.01 |
| B 50 | **21.60** | .890 | 4.10 |
| C auto (what the screen shows) | 19.79 | .860 | **3.82** |
| C 50 | 19.98 | .882 | 3.96 |
| AOD-Net | 19.71 | .896 | 4.30 |

PSNR and SSIM: 100 synthetic haze pairs (SOTS outdoor). NIQE: 101 Foggy Driving photos. C scores lower than B on PSNR and SSIM because it changes contrast on purpose.

## Haze estimate

Separating foggy from clear photos, on scenes held out from fitting (AUC, 1.0 is perfect): SOTS haze .968, DAWN fog .925, Foggy Driving .892. Median score: clear .32, foggy .67 to .80. It is an indicator, not a visibility distance. On the 400 ordinary photos above, 71 scored over the 0.4 threshold and got some haze removal; pale or low-contrast scenes cause this.

Fitting used clear and foggy labels from these datasets, never the object boxes.

## App tests

| Check | Result |
|---|---|
| 19 unit tests (decode, NMS, tracker, guided filter, governor, layout) | Pass |
| Portrait and landscape with a simulated camera playing a real fog photo, headless Chromium | Pass: detection, tracking, compare, A/B/C test, details, stop |
| Processor-only mode, photo mode | Pass |
| WebGPU output against native runtime | Same to within 0.00002 (software GPU) |
| Slow or missing WebGPU switches to WebAssembly | Pass |
| Offline launch after one online visit | Pass |
| Network requests | Own address only, all GET |
| JavaScript memory while running | Steady at about 4 MB over 30 s (excludes model, GPU and camera memory) |

## Not done

- **iPhone hardware**: frame rate, heat, memory, camera interruption and Safari behaviour are untested on a device. Interruption handling is written but has never met a real phone call.
- **ACDC and Foggy Cityscapes**: both need a registered account, so they were not used.
- **RTTS**: a random 697 of 4,322 photos.
- **Video**: tracking has unit tests and was watched on a panning still. There was no labelled fog video, so tracking accuracy is unmeasured.
- **Headlight glare, wet roads, partly hidden objects**: present in the photos, but not labelled separately, so there are no separate scores.
- **Traffic lights, stop signs, animals**: the model knows these classes, but the fog datasets do not label them, so their accuracy in fog is unmeasured. Of traffic signs, it knows **only stop signs**.
- **Other neural dehazers** (FFA-Net, DehazeFormer and similar): ruled out on cost from their published designs, not run.

## Reproduce

```
python eval/unlock_yolox.py IN.onnx OUT.onnx        # model input shapes
node eval/enhance.mjs LIST OUT "B_auto:dehazed:auto,C_auto:enhanced:auto"
python eval/run_det.py yolox_nano_r640 dawn_fog --data D --models M --out O --tag B_auto --images OUT/B_auto
python eval/score.py --data D --out O
python eval/compare.py --data D --out O
python eval/quality.py pairs GT_DIR LIST B_auto=OUT/B_auto
```

Datasets are not included. Get them from their owners under their own terms.

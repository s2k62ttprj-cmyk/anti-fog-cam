# Architecture and technical decisions

```
camera / file ─► upload to GPU ─► haze estimate (160 px) ─► enhancement (full size) ─► screen
                     │                   ▲                                              ▲
                     │                   └── CPU: airlight, fog score, CLAHE curves     │
                     └─► detector input (≤ 640 px) ─► worker: YOLOX ─► tracker ─► overlay
```

Display and detection run at independent rates. Nothing on the display path waits for the detector; if it is busy, that frame is simply not analysed.

| Module | Job |
|---|---|
| `src/fog/` | Fog engine. `shaders.ts` + `gpu.ts` (WebGL2), `cpu.ts` (fallback), `analysis.ts` (statistics, airlight, CLAHE), `params.ts` (strength → shader settings) |
| `src/detect/` | `detector.ts` (backend choice, crash guard), `worker.ts` (inference), `yolox.ts` (decode, NMS), `labels.ts` (road classes) |
| `src/track/` | Two-stage association, constant-velocity prediction, label voting |
| `src/pipeline.ts` | Camera lifecycle, scheduling, quality governor, timing |
| `src/overlay.ts`, `src/ui/` | Boxes and interface |
| `eval/` | Dataset evaluation through the shipping shaders |

## 1. Fog reduction: dark channel prior + guided filter in WebGL2

Chosen: He et al.'s dark channel prior, transmission refined with a fast guided filter computed at 160 px and applied at full size, then CLAHE, gamma, saturation, noise reduction and halo-limited sharpening in one full-resolution pass.

Why not a neural network: AOD-Net, the smallest published one, was run on the same images (see TESTING.md). It needs five full-resolution convolutions with up to 7×7 kernels for a result that measured worse here on SSIM, PSNR, NIQE and detection. Larger networks (DehazeFormer, FFA-Net and similar) are designed for desktop GPUs and were ruled out on cost without being benchmarked.

Trade-offs, stated plainly:

- The dark channel prior assumes something dark in every neighbourhood. White vehicles, snow and pale sky break that and get darkened. Transmission is floored at 0.22, which also caps noise amplification at about 4.5×.
- Colour amplification is limited where little light gets through. Without this, faint camera tints became strong green and blue casts.
- It only re-scales light the camera recorded. It cannot invent detail, and it cannot reveal anything through opaque fog.
- Night scenes get weaker settings, because lamps are easily mistaken for airlight.

WebGL2 rather than WebGPU for pictures: WebGL2 is in every iOS since 15; WebGPU is on by default only from iOS 26 ([caniuse](https://caniuse.com/webgpu)). These passes gain nothing from compute shaders.

## 2. Detector: YOLOX, with its input size unlocked

Seven models were measured on 101 real foggy driving photos. Tables are in [TESTING.md](TESTING.md).

- **YOLOX** (Apache-2.0) is purely convolutional. The official exports are fixed at 416×416, which wastes 44% of a 16:9 frame on padding. `eval/unlock_yolox.py` rewrites the shapes and leaves the weights alone, so the app feeds camera-shaped inputs and can trade size for speed with a single loaded model.
- **D-FINE-nano** scored higher at 640×640, but collapses at any other size, so it cannot adapt to a slow or hot phone.
- **RF-DETR-nano** was the most accurate, at about 110 MB.
- **EfficientDet-Lite0**, MediaPipe's default detector, found the fewest objects.
- **Ultralytics YOLO** models were not used: they are AGPL-3.0, which would bind the whole app.

WebGPU devices get YOLOX-Tiny; WebAssembly devices get YOLOX-Nano.

**What it looks at:** the picture with haze removed at automatic strength, because that measured best (TESTING.md). This is independent of the slider and of whether enhancement is on screen. Processor-only devices use the original, since their haze removal runs at 320 px.

## 3. Runtime: ONNX Runtime Web, one build per backend

- The default `ort.min.js` bundle makes WebKit allocate 5–7 GB even for CPU inference ([#33516](https://github.com/microsoft/onnxruntime/issues/33516), [#26827](https://github.com/microsoft/onnxruntime/issues/26827)). The app loads the WebAssembly-only build for CPU and the separate WebGPU build otherwise, never the combined one.
- WebGPU is tried first where present. It is abandoned for WebAssembly if start-up fails, if a small test frame takes over 350 ms, after three errors in a row, or if the page died during WebGPU start-up last time.
- WebAssembly threads need cross-origin isolation. GitHub Pages cannot send those headers, so the service worker adds them; they apply from the second launch.

## 4. Scheduling on a phone

- Frame size steps through 1280 → 960 → 720 → 540, and detector size through 640 → 512 → 416 → 320, from measured cost. Steps down take about 1.5 s; steps up are slow, and a level that failed is left alone for a minute.
- Detection is capped at 15 passes a second and always idles for at least a fifth of its own run time, to limit heat. Safari exposes no temperature or memory reading, so slowdown is the only signal available.
- One texture upload per frame. Buffers and textures are reused. Pixels come back through fenced asynchronous reads.

## 5. Showing uncertainty

- A box appears after two sightings, or one at 65% or more. Weak detections (15–35%) can keep an existing box alive but never create one.
- Below 50%, or when the label keeps changing, the box is dashed and reads "Possible car".
- After two passes without a sighting the box fades and reads "last seen", then goes. Such boxes are not counted as "in view".

## iOS limits the app works around

| Limit | Handling |
|---|---|
| No element full screen on iPhone ([caniuse](https://caniuse.com/fullscreen)) | Hides controls, and explains Add to Home Screen |
| Camera paused by calls, other apps or locking | Says the picture is not live, clears boxes, reopens the camera |
| WebGL context loss | Rebuilds all GPU state |
| SIMD WebAssembly needs iOS 16.4 | Below that, detection reports itself unavailable; fog reduction still works |

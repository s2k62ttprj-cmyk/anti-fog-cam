# Performance report

**No iPhone figures exist yet.** The numbers below come from a 4-core Linux container with no graphics chip, where WebGL is emulated on the processor. They show the pipeline works and adapts. They do not predict iPhone speed in either direction.

## Targets

| | Target on a recent iPhone |
|---|---|
| Display | 30 fps |
| Picture processing | under 26 ms, or the frame size steps down |
| Detection | 5 to 15 passes a second; over 210 ms the detector size steps down |

## Measured in the container

Headless Chromium, simulated 30 fps camera, YOLOX-Nano on WebAssembly with 3 threads:

| | Landscape | Portrait | Processor-only mode |
|---|---|---|---|
| Camera | 31 fps | 30 fps | 31 fps |
| Display | 13 fps | 12 fps | 18 fps |
| Picture processing | 54 ms | 67 ms | 41 ms |
| Detector | 124 ms | 84 ms | 110 ms |
| Reading pixels back | 66 ms | 102 ms | 9 ms |
| Tracking | 0.09 ms | 0.09 ms | 0.19 ms |
| Drawing boxes | 0.33 ms | 0.22 ms | 0.31 ms |
| Picture delay | 99 ms | 97 ms | 58 ms |
| Box delay | 253 ms | 257 ms | 212 ms |
| Frame size after stepping down | 540 | 540 | 320 (fixed) |

Landscape and portrait ran at the same time and so slowed each other; the same is true of processor-only mode and the photo test.

AOD-Net, for comparison, took about 220 to 279 ms for one 1280×720 frame on one CPU thread.

## Download

| | WebAssembly | WebGPU |
|---|---|---|
| Runtime | 14.8 MB (3.9 MB compressed) | 28.7 MB (7.3 MB compressed) |
| Model | 3.6 MB | 20.2 MB |

Cached after the first launch where the service worker is available.

## Measure your iPhone

Open the app, start the camera, then **Details**. Every figure there is measured live; "Not measured" means exactly that.

1. Note Display, Picture processing, Detector and Box delay after one minute.
2. Leave it running for 15 minutes on a mount and note them again. A clear slowdown means heat is limiting the phone. Safari gives web pages no temperature or memory reading, so this is the only signal.
3. Add `?backend=wasm` to the address to compare against WebAssembly on a phone that uses WebGPU. This works on your own hosting, not inside claude.ai.

# Attribution and licences

## Shipped in the app

| Component | Licence | Notes |
|---|---|---|
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) Nano and Tiny, © Megvii | Apache-2.0 | Official COCO weights, unchanged. **Modified:** fixed input shapes were made flexible by `eval/unlock_yolox.py` |
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) | MIT | |
| [React](https://github.com/facebook/react) | MIT | |
| [Overpass](https://github.com/RedHatOfficial/Overpass) typeface | OFL-1.1 | |

The YOLOX weights were trained on [COCO](https://cocodataset.org), whose photos carry their own Flickr licences. Check this if you plan commercial use.

Full Apache-2.0 text: `public/licenses/Apache-2.0.txt`.

## Used only for evaluation, not shipped

| Item | Terms |
|---|---|
| [Foggy Driving](https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/) (Sakaridis, Dai, Van Gool: *Semantic Foggy Scene Understanding with Synthetic Data*, IJCV 2018) | Non-commercial only |
| RESIDE (RTTS, SOTS) | Research use; see its site |
| DAWN | See its site |
| COCO val2017 | Annotations CC BY 4.0; photos under Flickr terms |
| AOD-Net weights ([PyTorch-Image-Dehazing](https://github.com/MayankSingal/PyTorch-Image-Dehazing)) | MIT |
| D-FINE, RF-DETR, NanoDet, EfficientDet-Lite0 | Apache-2.0 |

No dataset photo is in this repository.

The five haze-score weights in `src/fog/analysis.ts` were fitted partly on Foggy Driving. Its licence bars commercial use of derivative works, so refit them without it (`eval/calibrate_fog.py`) before any commercial use.

## Methods

- He, Sun, Tang: *Single Image Haze Removal Using Dark Channel Prior*, CVPR 2009
- He, Sun: *Fast Guided Filter*, 2015
- Zuiderveld: *Contrast Limited Adaptive Histogram Equalization*, 1994
- Li et al.: *AOD-Net: All-in-One Dehazing Network*, ICCV 2017
- Ge et al.: *YOLOX: Exceeding YOLO Series in 2021*
- Zhang et al.: *ByteTrack*, ECCV 2022

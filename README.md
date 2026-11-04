# AT-YOLO11

[中文说明](README.zh-CN.md)

AT-YOLO11 is an underwater fish detector designed for clear, moderate-turbidity, and severe-turbidity conditions. This repository contains the final model implementation, model and dataset configurations, and the training entry point.

## Method

The default model configuration combines:

- a deep `TurbidityHead` that estimates image-level turbidity features;
- a `TABlock` that modulates the P4 neck feature;
- three-scale YOLO detection heads.

The default configuration is [`ultralytics/cfg/models/11/yolo11-TurbidityHead-Deep-TABlock-P4.yaml`](ultralytics/cfg/models/11/yolo11-TurbidityHead-Deep-TABlock-P4.yaml).

## BC-TurbiNet Dataset

BC-TurbiNet is the underwater fish detection dataset used by this project, in YOLO format with one class, `fish`.

All three directories contain the **same shared training set of 1,200 images**: 600 clear, 400 moderately turbid, and 200 severely turbid images. There are 1,200 unique training images in total. Directory names identify the conditions of their validation and test splits; they do not indicate a condition-specific training set.

The shared training-set composition is:

| Training condition | Images |
| --- | ---: |
| Clear | 600 |
| Moderate turbidity | 400 |
| Severe turbidity | 200 |
| Total | 1,200 |

| Directory | Training set | Validation condition and count | Test condition and count |
| --- | --- | --- | --- |
| `expqingxi` | Same shared mixed set, 1,200 images | Clear, 200 | Clear, 200 |
| `expzhonghun` | Same shared mixed set, 1,200 images | Moderate turbidity, 200 | Moderate turbidity, 200 |
| `expyz` | Same shared mixed set, 1,200 images | Severe turbidity, 200 | Severe turbidity, 200 |

Download `expqingxi.tar.gz`, `expzhonghun.tar.gz`, and `expyz.tar.gz` from the [`bc-turbinet-v1.0` release](https://github.com/liuxiaodada/AT-YOLO11/releases/tag/bc-turbinet-v1.0), then extract them into `datasets/`:

```bash
mkdir -p datasets
tar -xzf expqingxi.tar.gz -C datasets
tar -xzf expzhonghun.tar.gz -C datasets
tar -xzf expyz.tar.gz -C datasets
```

The resulting layout should be:

```text
datasets/
├── expqingxi/
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── expzhonghun/
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
└── expyz/
    ├── images/{train,val,test}/
    └── labels/{train,val,test}/
```

## Installation

Python 3.8 or later is required.

```bash
git clone https://github.com/HZAUSmartFisheries/AT-YOLOv11.git
cd AT-YOLOv11
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Training and evaluation

Run one seed as a quick check:

```bash
python tools/run_at_yolov11_seeds.py --seeds 0 --epochs 150 --batch 32 --imgsz 640 --device 0
```

Run the default five-seed experiment:

```bash
python tools/run_at_yolov11_seeds.py --seeds 0 1 2 3 4 --epochs 150 --batch 32 --imgsz 640 --device 0
```

The script loads one copy of the shared mixed training set from `expyz/images/train` (600 clear, 400 moderate, and 200 severe images), without combining duplicate training copies from the three directories. It validates jointly on all three validation splits (600 images total) and evaluates each held-out test split separately (200 images each). Outputs are written under `runs/detect/at_yolov11_seed_experiments/`.

## Project files

- `ultralytics/data/turbidity.py`: turbidity feature and pseudo-label utilities.
- `ultralytics/data/dataset.py`: pre-augmentation turbidity target integration.
- `ultralytics/nn/modules/conv.py`: `TurbidityHead` and `TABlock` implementations.
- `ultralytics/nn/tasks.py`: AT-YOLO11 forward routing and model parsing.
- `ultralytics/utils/loss.py`: AT-YOLO11 training loss integration.
- `ultralytics/cfg/models/11/yolo11-TurbidityHead-Deep-TABlock-P4.yaml`: final model architecture.
- `tools/run_at_yolov11_seeds.py`: repeatable multi-seed training and three-condition evaluation.

## License

The code is based on Ultralytics and is distributed under the [AGPL-3.0 License](LICENSE). Terms for BC-TurbiNet are provided with the dataset release.

## Acknowledgments

This project builds on [Ultralytics](https://github.com/ultralytics/ultralytics).

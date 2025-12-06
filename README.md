# Machine Learning Challenge for SAR-RARP50

**Author:** Wenze Kang  
**Project:** Machine Learning Challenge  
**Date:** December 2025  

This repository contains my implementation for the **semantic segmentation of robotic surgical tools** using the **SAR-RARP50** dataset.  
The task involves assigning a semantic label to every pixel in RGB frames extracted from robotic-assisted radical prostatectomy procedures.

The project is implemented using the **MMSegmentation** framework, with **custom dataset handling**, **customized configuration**, and **my own inference scripts**.  
Two experimental pipelines are included:

1. **Main Experiment (Report Version)**  
   - 9 classes (no background)  
   - Modified decoder inspired by Attention-UNet  
   - Training schedule: **50k iterations**  
   - Scripts: `train.py`, `config.py`, `batch_inference.py`, `image_inference.py`

2. **Backup Baseline (Fully Runnable)**  
   - UPerNet–ResNet50  
   - Original 10 classes (including background)  
   - Training schedule: **50k iterations**  
   - Script: `train_backup.py`

---

## 1. Overview

The SAR-RARP50 dataset consists of video recordings from 50 real robotic surgeries, each containing dense pixel annotations for surgical instruments.  
Frames exhibit challenges such as:

- blood occlusion  
- complex lighting  
- thin structures (thread, needle)  
- fast tool motion  

My implementation includes:

- A **custom MMSeg dataset class** (`SARRARP50`)  
- A **9-class segmentation model** for the main experiment  
- **Batch inference** script for generating all masks  
- A **stable UPerNet baseline** for reproducibility  
- Environment setup, config file, and training logic  

This repository is structured so the entire pipeline can be reproduced easily, while separating the research-oriented model from the backup runnable implementation.

---

## 2. Repository Structure



Current important files and folders:

```text
SAR-RARP50/
├── .venv/                     # Local virtual environment (not uploaded to GitHub)
├── checkpoints/               # Pretrained weights (not uploaded to GitHub)
├── configs/                   # MMSeg base configs (only some are used)
├── data/                      # SAR-RARP50 frames and labels (not uploaded)
├── mmseg/                     # MMSegmentation library (third-party)
├── results/                   # Visualized outputs / figures
├── results_masks/             # Predicted masks from my inference scripts
│
├── batch_inference.py         # My batch inference script for all images
├── config.py                  # Main experiment config (9 classes, no background)
├── image_inference.py         # Single-image inference + visualization
├── train.py                   # My main experiment / training script (Attention-UNet style)
├── train_backup.py            # Runnable UPerNet-ResNet50 baseline (10 classes incl. background)
│
├── requirements.txt           # Minimal dependency list
├── README.md                  # This file
├── LICENSE                    # License from MMSegmentation
└── LICENSES.md                # Additional license information
```

## 3. Environment Setup

Recommended environment: **WSL2 + Conda + Python 3.8**

```bash
conda create -n sar_mmseg python=3.8 -y
conda activate sar_mmseg


pip install torch==1.12.0+cu116 torchvision==0.13.0+cu116 torchaudio==0.12.0 \
    --extra-index-url https://download.pytorch.org/whl/cu116

pip install -U openmim
mim install mmengine
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu116/torch1.12.0/index.html

pip install -r requirements.txt
```

## 4. Dataset Preparation
The SAR-RARP50 dataset is available at:

Train: https://rdr.ucl.ac.uk/articles/dataset/SAR-RARP50_train_set/24932529

Test: https://rdr.ucl.ac.uk/articles/dataset/SAR-RARP50_test_set/24932499

After extraction, your directory should look like:
```text
data/
├── images/        # e.g., video_01_000012300.png
├── labels/        # segmentation maps with class IDs (0–9)
└── splits/
    ├── train.txt
    ├── val.txt
    └── test.txt
```
Each text file lists filenames without extensions, e.g.:
```text
video_05_000003900
video_05_000003960
...
```

## 5. Inference
```bash
python image_inference.py \
  --input_image data/images/video_05_000003900.png \
  --model checkpoints/iter_100000.pth
```
The predicted segmentation mask is saved to results/.

Generate masks for all frames in data/images:
```bash
python batch_inference.py \
  --config config.py \
  --checkpoint checkpoints/iter_100000.pth \
  --img_dir data/images \
  --out_dir results_masks \
  --device cpu
```

## 6. Training
```bash
python train.py
python train_backup.py #(only when train.py is not work)
```
Key modifications in config.py:
Decoder inspired by Attention-UNet
No background class (9 classes total)
Training length: 50,000 iterations
Custom palette for SAR-RARP50

## 7. Results
```bash
results_masks/
```
The model successfully segments:

Tool shaft/
Tool wrist/
Tool clasper/
Suturing needle/
Thread/
Clamps/
Catheter/
Needle holder/

Even under challenging conditions such as motion blur, glare, tool overlap, and occlusion.

## 8. References
1.MMsegmentation Contributors.
OpenMMLab Semantic Segmentation Toolbox and Benchmark.
https://github.com/open-mmlab/mmsegmentation

2.Yee, J., Ha, S., Mehra, M., et al.
SAR-RARP50: A Surgical Action Recognition and Robotic-Assisted Radical Prostatectomy Dataset and Challenge.
Medical Image Analysis, 2024.
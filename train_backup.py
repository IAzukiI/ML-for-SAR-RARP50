#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SAR-RARP50 Surgical Tool Segmentation (UPerNet backup version)
--------------------------------------------------------------

Author: Wenze Kang

Description:
    This script provides a clean, runnable baseline for the SAR-RARP50 surgical
    tool segmentation task using MMSegmentation.

    The model is a UPerNet-ResNet50 configuration adapted to the SAR-RARP50
    dataset. This version keeps the original 10 classes (including Background)
    to stay fully compatible with the official labels and pretrained weights.
    It is mainly used as a stable backup implementation in the repository.

    Main components:
        1) Custom SAR-RARP50 dataset wrapper
        2) Config customization for data / model / training schedule
        3) Optional training entry (50k iterations)
        4) Simple inference demo on a few frames
"""

import os.path as osp
from typing import List

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mmcv
import numpy as np
from PIL import Image

from mmcv import Config
from mmseg.apis import (
    inference_segmentor,
    set_random_seed,
    show_result_pyplot,
    train_segmentor,
)
from mmseg.datasets import build_dataset
from mmseg.datasets.builder import DATASETS
from mmseg.datasets.custom import CustomDataset
from mmseg.models import build_segmentor



# Basic dataset and visualization settings


DATA_ROOT = "data"
IMG_DIR = "images"
ANN_DIR = "labels"

# Original 10 classes including Background (for maximum compatibility)
CLASSES: List[str] = [
    "Background",
    "Tool clasper",
    "Tool wrist",
    "Tool shaft",
    "Suturing needle",
    "Thread",
    "Suction tool",
    "Needle holder",
    "Clamps",
    "Catheter",
]

PALETTE: List[List[int]] = [
    [128, 128, 128],
    [129, 127, 38],
    [120, 69, 125],
    [53, 125, 34],
    [0, 11, 123],
    [118, 20, 12],
    [122, 81, 25],
    [241, 134, 51],
    [120, 240, 90],
    [244, 20, 57],
]



# Custom dataset wrapper


@DATASETS.register_module()
class SARRARP50(CustomDataset):
    """SAR-RARP50 dataset wrapper for MMSegmentation.

    The dataset consists of RGB frames and pixel-wise labels stored as PNG
    images. Label values are in [0, 9] and correspond to the CLASSES defined
    above.
    """

    CLASSES = CLASSES
    PALETTE = PALETTE

    def __init__(self, split, **kwargs):
        super().__init__(
            img_suffix=".png",
            seg_map_suffix=".png",
            split=split,
            **kwargs,
        )
        assert osp.exists(self.img_dir), f"Image dir not found: {self.img_dir}"
        assert self.split is not None, "Split file path must be provided."



# Visualization helper (optional)


def visualize_sample(image_path: str, label_path: str) -> None:
    """Plot an RGB frame and the corresponding segmentation map."""
    img = mmcv.imread(image_path)
    label = Image.open(label_path).convert("L")

    plt.figure(figsize=(12, 5))

    # RGB frame
    plt.subplot(1, 2, 1)
    plt.title("RGB Image")
    plt.imshow(mmcv.bgr2rgb(img))
    plt.axis("off")

    # Segmentation map with palette
    label.putpalette(np.array(PALETTE, dtype=np.uint8))
    label_color = label.convert("RGB")

    plt.subplot(1, 2, 2)
    plt.title("Segmentation Map")
    plt.imshow(label_color)
    plt.axis("off")

    # Legend
    patches = [
        mpatches.Patch(color=np.array(PALETTE[i]) / 255.0, label=CLASSES[i])
        for i in range(len(CLASSES))
    ]
    plt.legend(
        handles=patches,
        bbox_to_anchor=(1.05, 1),
        loc=2,
        borderaxespad=0.0,
        fontsize="small",
    )
    plt.tight_layout()
    plt.show()



# Build and customize UPerNet config


def build_cfg() -> Config:
    """Load a UPerNet-R50 config and adapt it to SAR-RARP50."""
    # Base config: UPerNet-ResNet50 trained on VOC
    cfg = Config.fromfile("configs/upernet/upernet_r50_512x512_40k_voc12aug.py")

    # Device
    cfg.device = "cuda"

    # Normalization: single GPU -> BN
    cfg.norm_cfg = dict(type="BN", requires_grad=True)
    cfg.model.backbone.norm_cfg = cfg.norm_cfg
    cfg.model.decode_head.norm_cfg = cfg.norm_cfg
    if cfg.model.get("auxiliary_head", None) is not None:
        cfg.model.auxiliary_head.norm_cfg = cfg.norm_cfg

    # Number of classes for decode and auxiliary heads
    cfg.model.decode_head.num_classes = len(CLASSES)
    if cfg.model.get("auxiliary_head", None) is not None:
        cfg.model.auxiliary_head.num_classes = len(CLASSES)

    # Dataset settings
    cfg.dataset_type = "SARRARP50"
    cfg.data_root = DATA_ROOT

    cfg.data.samples_per_gpu = 8
    cfg.data.workers_per_gpu = 2

    cfg.img_norm_cfg = dict(
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True,
    )

    # Training pipeline
    cfg.crop_size = (512, 512)
    cfg.train_pipeline = [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations"),
        dict(type="Resize", img_scale=(1920, 1080), ratio_range=(0.5, 2.0)),
        dict(type="RandomCrop", crop_size=cfg.crop_size, cat_max_ratio=0.75),
        dict(type="RandomFlip", flip_ratio=0.5),
        dict(type="PhotoMetricDistortion"),
        dict(type="Normalize", **cfg.img_norm_cfg),
        dict(type="Pad", size=cfg.crop_size, pad_val=0, seg_pad_val=255),
        dict(type="DefaultFormatBundle"),
        dict(type="Collect", keys=["img", "gt_semantic_seg"]),
    ]

    # Test / validation pipeline
    cfg.test_pipeline = [
        dict(type="LoadImageFromFile"),
        dict(
            type="MultiScaleFlipAug",
            img_scale=(1920, 1080),
            flip=False,
            transforms=[
                dict(type="Resize", keep_ratio=True),
                dict(type="RandomFlip"),
                dict(type="Normalize", **cfg.img_norm_cfg),
                dict(type="ImageToTensor", keys=["img"]),
                dict(type="Collect", keys=["img"]),
            ],
        ),
    ]

    # Data dictionaries
    cfg.data.train.type = cfg.dataset_type
    cfg.data.train.data_root = cfg.data_root
    cfg.data.train.img_dir = IMG_DIR
    cfg.data.train.ann_dir = ANN_DIR
    cfg.data.train.pipeline = cfg.train_pipeline
    cfg.data.train.split = "splits/train.txt"

    cfg.data.val.type = cfg.dataset_type
    cfg.data.val.data_root = cfg.data_root
    cfg.data.val.img_dir = IMG_DIR
    cfg.data.val.ann_dir = ANN_DIR
    cfg.data.val.pipeline = cfg.test_pipeline
    cfg.data.val.split = "splits/val.txt"

    cfg.data.test.type = cfg.dataset_type
    cfg.data.test.data_root = cfg.data_root
    cfg.data.test.img_dir = IMG_DIR
    cfg.data.test.ann_dir = ANN_DIR
    cfg.data.test.pipeline = cfg.test_pipeline
    cfg.data.test.split = "splits/test.txt"

    # Pretrained weights for UPerNet-R50
    cfg.load_from = (
        "./checkpoints/"
        "upernet_r50_512x512_40k_voc12aug_20200613_162257-ca9bcc6b.pth"
    )

    # Work directory (checkpoints & logs)
    cfg.work_dir = "./work_dirs_upernet"

    # Training schedule: 50k iterations (instead of 100k)
    cfg.runner.max_iters = 50000
    cfg.log_config.interval = 500
    cfg.evaluation.interval = 2000
    cfg.checkpoint_config.interval = 2000

    # Random seed
    cfg.seed = 0
    set_random_seed(0, deterministic=False)
    cfg.gpu_ids = range(1)

    return cfg



# Training wrapper


def train_model(cfg: Config) -> None:
    """Build datasets and model, then start training."""
    datasets = [build_dataset(cfg.data.train)]
    model = build_segmentor(cfg.model)

    # Set class names for visualization
    model.CLASSES = datasets[0].CLASSES

    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    train_segmentor(
        model,
        datasets,
        cfg,
        distributed=False,
        validate=True,
        meta=dict(),
    )



# Inference demo


def demo_inference(cfg: Config, img_paths: List[str]) -> None:
    """Run inference on a list of images and visualize the predictions."""
    model = build_segmentor(cfg.model)
    model.cfg = cfg  # required by show_result_pyplot

    for img_path in img_paths:
        if not osp.exists(img_path):
            continue
        img = mmcv.imread(img_path)
        result = inference_segmentor(model, img)
        plt.figure(figsize=(8, 6))
        show_result_pyplot(model, img, result, PALETTE)



#  Main entry


if __name__ == "__main__":
    # Optional quick visualization
    example_img = osp.join(DATA_ROOT, "images", "video_05_000003900.png")
    example_label = osp.join(DATA_ROOT, "labels", "video_05_000003900.png")
    if osp.exists(example_img) and osp.exists(example_label):
        visualize_sample(example_img, example_label)

    cfg = build_cfg()
    print("==== Final UPerNet Config (backup version) ====")
    print(cfg.pretty_text)

    # NOTE: Training can be expensive; uncomment the next line only if needed.
    # train_model(cfg)

    # Simple inference demo (requires a trained checkpoint)
    demo_imgs = [
        "data/images/video_06_000018240.png",
        "data/images/video_42_000013260.png",
        "data/images/video_50_000012780.png",
    ]
    demo_inference(cfg, demo_imgs)

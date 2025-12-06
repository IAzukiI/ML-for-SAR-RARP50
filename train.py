#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SAR-RARP50 Surgical Tool Segmentation
-------------------------------------

Author: Wenze Kang
Description:
    Training and inference script for semantic segmentation on the SAR-RARP50
    dataset using MMSegmentation. The model adopts a ResNet-50 encoder and an
    Attention-UNet-style decoder. The dataset is treated as a 9-class problem
    without an explicit background class.

    This script includes:
        1) Dataset definition and visualization utilities
        2) Config construction and customization
        3) Training entry point (50k iterations)
        4) Inference demo on several validation images
"""

import os
import os.path as osp
from typing import List

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mmcv
import numpy as np
from PIL import Image

from mmcv import Config
from mmseg.apis import (
    set_random_seed,
    train_segmentor,
    inference_segmentor,
    show_result_pyplot,
)
from mmseg.datasets import build_dataset
from mmseg.datasets.builder import DATASETS
from mmseg.datasets.custom import CustomDataset
from mmseg.models import build_segmentor



# Basic dataset settings


DATA_ROOT = "data"
IMG_DIR = "images"
ANN_DIR = "labels"

# 9 classes (no explicit background class)
CLASSES: List[str] = [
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

# Color palette (RGB) for visualization
PALETTE: List[List[int]] = [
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
class SARRARP50Dataset(CustomDataset):
    """Custom dataset for SAR-RARP50 semantic segmentation.

    The dataset consists of RGB frames extracted from RARP videos and their
    corresponding pixel-wise annotations. All pixels are assigned to one of
    the nine instrument-related classes defined above.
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
        assert self.split is not None, "Split file must be provided."



# Utility: visualize a raw image and its label map


def visualize_sample(image_path: str, label_path: str) -> None:
    """Visualize one RGB frame and its corresponding label map."""
    img = mmcv.imread(image_path)
    label = Image.open(label_path).convert("L")

    plt.figure(figsize=(12, 5))

    # RGB image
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

    # Legend for the classes
    patches = [
        mpatches.Patch(
            color=np.array(PALETTE[i]) / 255.0,
            label=CLASSES[i],
        )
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



# Build and customize config


def build_cfg() -> Config:
    """Load a base config and adapt it to SAR-RARP50.

    The base config is a UPerNet-ResNet50 model; we replace the decoder with
    an Attention-UNet-style head (assumed to be implemented as AttUNetHead).
    """
    # Load a reasonably close base config from MMSegmentation
    cfg = Config.fromfile("configs/upernet/upernet_r50_512x512_40k_voc12aug.py")

    # Device
    cfg.device = "cuda"

    # Norm config: single GPU -> BN
    cfg.norm_cfg = dict(type="BN", requires_grad=True)
    cfg.model.backbone.norm_cfg = cfg.norm_cfg

    # --- Decoder: switch to custom Attention-UNet-style head ----------------
    # NOTE: AttUNetHead is assumed to be implemented under
    # mmseg.models.decode_heads.att_unet_head.AttUNetHead
    # If not implemented, this part serves as a conceptual design.
    cfg.model.decode_head.type = "AttUNetHead"
    cfg.model.decode_head.num_classes = len(CLASSES)
    cfg.model.decode_head.norm_cfg = cfg.norm_cfg

    # Auxiliary head is optional; here we keep it but align num_classes.
    if cfg.model.get("auxiliary_head", None) is not None:
        cfg.model.auxiliary_head.num_classes = len(CLASSES)
        cfg.model.auxiliary_head.norm_cfg = cfg.norm_cfg

    # Dataset settings
    cfg.dataset_type = "SARRARP50Dataset"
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

    # Train / val / test data
    cfg.data.train.type = "SARRARP50Dataset"
    cfg.data.train.data_root = cfg.data_root
    cfg.data.train.img_dir = IMG_DIR
    cfg.data.train.ann_dir = ANN_DIR
    cfg.data.train.pipeline = cfg.train_pipeline
    cfg.data.train.split = "splits/train.txt"

    cfg.data.val.type = "SARRARP50Dataset"
    cfg.data.val.data_root = cfg.data_root
    cfg.data.val.img_dir = IMG_DIR
    cfg.data.val.ann_dir = ANN_DIR
    cfg.data.val.pipeline = cfg.test_pipeline
    cfg.data.val.split = "splits/val.txt"

    cfg.data.test.type = "SARRARP50Dataset"
    cfg.data.test.data_root = cfg.data_root
    cfg.data.test.img_dir = IMG_DIR
    cfg.data.test.ann_dir = ANN_DIR
    cfg.data.test.pipeline = cfg.test_pipeline
    cfg.data.test.split = "splits/test.txt"

    # Pretrained weights for the encoder
    cfg.load_from = "./checkpoints/upernet_r50_512x512_40k_voc12aug_20200613_162257-ca9bcc6b.pth"

    # Work directory (checkpoints + logs)
    cfg.work_dir = "./work_dirs_attunet"

    # Training schedule: 50k iterations instead of 100k
    cfg.runner.max_iters = 50000
    cfg.log_config.interval = 500
    cfg.evaluation.interval = 2000
    cfg.checkpoint_config.interval = 2000

    # Random seed
    cfg.seed = 0
    set_random_seed(0, deterministic=False)
    cfg.gpu_ids = range(1)

    return cfg



# Training entry


def train_model(cfg: Config) -> None:
    """Build dataset and model, then start training."""
    datasets = [build_dataset(cfg.data.train)]
    model = build_segmentor(cfg.model)

    # Set CLASSES for visualization during inference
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
    """Run inference on a list of image paths and visualize results."""
    model = build_segmentor(cfg.model)
    # Load weights from the latest checkpoint in work_dir if available
    # or directly from cfg.load_from.
    if osp.isdir(cfg.work_dir):
        latest_ckpt = osp.join(cfg.work_dir, "latest.pth")
        if osp.exists(latest_ckpt):
            cfg.load_from = latest_ckpt

    model.cfg = cfg  # for show_result_pyplot
    for img_path in img_paths:
        img = mmcv.imread(img_path)
        result = inference_segmentor(model, img)
        plt.figure(figsize=(8, 6))
        show_result_pyplot(model, img, result, PALETTE)



if __name__ == "__main__":
    # Optional: quick visualization of one image and its mask
    example_img = osp.join(DATA_ROOT, "images", "video_05_000003900.png")
    example_label = osp.join(DATA_ROOT, "labels", "video_05_000003900.png")
    if osp.exists(example_img) and osp.exists(example_label):
        visualize_sample(example_img, example_label)

    # Build config
    cfg = build_cfg()
    print("==== Final Config ====")
    print(cfg.pretty_text)

    # NOTE:
    # Training can be very time-consuming. Uncomment the following line
    # if you really want to launch training.
    #
    # train_model(cfg)

    # Demo inference on a few selected frames (requires trained weights)
    demo_images = [
        "data/images/video_06_000018240.png",
        "data/images/video_42_000013260.png",
        "data/images/video_50_000012780.png",
    ]
    demo_images = [p for p in demo_images if osp.exists(p)]
    if demo_images:
        demo_inference(cfg, demo_images)

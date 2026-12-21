#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Bicubic 红外图像超分辨率基线测试。

功能：
1. 只读取红外 LR 与红外 HR，不使用可见光；
2. 使用 torch.nn.functional.interpolate 的 bicubic 模式上采样；
3. 计算逐图 PSNR、SSIM 和平均指标；
4. 保存 Bicubic 重建图、逐图指标 CSV 与汇总 JSON；
5. 支持 data/infrared/test/GT 和 LR_x4 目录结构；
6. 同样支持 fixed_test/aligned、fixed_test/easy 等固定测试集根目录。

注意：
Bicubic 不使用可见光，因此 aligned/easy/medium/hard 四档可见光错位
在红外 LR/HR 完全相同的情况下，Bicubic 结果应完全一致。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple
from utils import Loss_PSNR, AverageMeter
from pytorch_ssim import SSIM
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

VALID_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
}


# ============================================================
# 1. 图像读取
# ============================================================

def list_image_files(folder: Path) -> List[Path]:
    files = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    ]
    files.sort(key=lambda path: path.name)

    if not files:
        raise RuntimeError(f"目录中没有找到图像：{folder}")

    return files


def read_thermal_gray(path: Path) -> np.ndarray:
    """读取红外图像为 H×W 单通道数组。"""
    with Image.open(path) as image:
        array = np.asarray(image)

    if array.ndim == 3:
        array = array[..., 0]

    return np.ascontiguousarray(array)


def normalize_to_float32(image: np.ndarray) -> np.ndarray:
    """将 uint8、uint16 或浮点图像归一化至 [0,1]。"""
    if np.issubdtype(image.dtype, np.integer):
        max_value = float(np.iinfo(image.dtype).max)
        image = image.astype(np.float32) / max_value
    else:
        image = image.astype(np.float32)
        if image.size > 0 and float(image.max()) > 1.0:
            image = image / 255.0

    return np.clip(image, 0.0, 1.0)


def thermal_to_tensor(image: np.ndarray) -> torch.Tensor:
    image = normalize_to_float32(image)
    image = np.ascontiguousarray(image[None, ...])
    return torch.from_numpy(image).float()


def save_gray_tensor(
    tensor: torch.Tensor,
    save_path: Path,
    bit_depth: int = 8,
) -> None:
    """保存 [1,H,W] 或 [H,W] 灰度 Tensor。"""
    tensor = tensor.detach().float().cpu().clamp(0.0, 1.0)

    if tensor.ndim == 3:
        tensor = tensor[0]
    elif tensor.ndim != 2:
        raise ValueError(f"不支持的输出形状：{tuple(tensor.shape)}")

    array = tensor.numpy()

    if bit_depth == 8:
        array = np.round(array * 255.0).astype(np.uint8)
        image = Image.fromarray(array, mode="L")
    elif bit_depth == 16:
        array = np.round(array * 65535.0).astype(np.uint16)
        image = Image.fromarray(array, mode="I;16")
    else:
        raise ValueError("bit_depth 只能为 8 或 16")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)


# ============================================================
# 2. 数据集
# ============================================================

class ThermalSRTestDataset(Dataset):
    def __init__(
        self,
        data_root: str = "data/data1",
        split: str = "test",
        upscale: int = 4,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.upscale = int(upscale)

        self.hr_dir = (
            self.data_root / "infrared" / split / "GT"
        )
        self.lr_dir = (
            self.data_root
            / "infrared"
            / split
            / f"LR_x{self.upscale}"
        )

        if not self.hr_dir.is_dir():
            raise FileNotFoundError(f"HR 目录不存在：{self.hr_dir}")
        if not self.lr_dir.is_dir():
            raise FileNotFoundError(f"LR 目录不存在：{self.lr_dir}")

        self.hr_files = list_image_files(self.hr_dir)

        missing = [
            path.name
            for path in self.hr_files
            if not (self.lr_dir / path.name).is_file()
        ]
        if missing:
            preview = ", ".join(missing[:10])
            raise FileNotFoundError(
                f"以下 HR 图像缺少对应 LR 文件：{preview}"
            )

    def __getitem__(self, index: int) -> Dict[str, object]:
        hr_path = self.hr_files[index]
        lr_path = self.lr_dir / hr_path.name

        hr = read_thermal_gray(hr_path)
        lr = read_thermal_gray(lr_path)

        expected_h = lr.shape[0] * self.upscale
        expected_w = lr.shape[1] * self.upscale

        if hr.shape[:2] != (expected_h, expected_w):
            raise ValueError(
                f"{hr_path.name} 尺寸不符合 x{self.upscale}："
                f"LR={lr.shape[:2]}, HR={hr.shape[:2]}, "
                f"期望 HR={(expected_h, expected_w)}"
            )

        return {
            "name": hr_path.name,
            "lr": thermal_to_tensor(lr),
            "hr": thermal_to_tensor(hr),
        }

    def __len__(self) -> int:
        return len(self.hr_files)


def calculate_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """按 batch 计算平均 PSNR。"""
    mse = torch.mean(
        (prediction - target) ** 2,
        dim=(1, 2, 3),
    )
    psnr = 10.0 * torch.log10(
        (data_range ** 2) / torch.clamp(mse, min=eps)
    )
    return psnr.mean()


def gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(
        window_size,
        device=device,
        dtype=dtype,
    )
    coords = coords - window_size // 2

    kernel_1d = torch.exp(
        -(coords ** 2) / (2.0 * sigma ** 2)
    )
    kernel_1d = kernel_1d / kernel_1d.sum()

    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    window = kernel_2d.expand(
        channels, 1, window_size, window_size
    ).contiguous()

    return window


def calculate_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """标准局部窗口 SSIM，返回 batch 平均值。"""
    if prediction.shape != target.shape:
        raise ValueError(
            f"SSIM 输入尺寸不一致："
            f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
        )

    _, channels, height, width = prediction.shape

    actual_window = min(window_size, height, width)
    if actual_window % 2 == 0:
        actual_window -= 1
    actual_window = max(actual_window, 1)

    window = gaussian_window(
        window_size=actual_window,
        sigma=sigma,
        channels=channels,
        device=prediction.device,
        dtype=prediction.dtype,
    )

    padding = actual_window // 2

    mu_x = F.conv2d(
        prediction,
        window,
        padding=padding,
        groups=channels,
    )
    mu_y = F.conv2d(
        target,
        window,
        padding=padding,
        groups=channels,
    )

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = (
        F.conv2d(
            prediction * prediction,
            window,
            padding=padding,
            groups=channels,
        )
        - mu_x_sq
    )
    sigma_y_sq = (
        F.conv2d(
            target * target,
            window,
            padding=padding,
            groups=channels,
        )
        - mu_y_sq
    )
    sigma_xy = (
        F.conv2d(
            prediction * target,
            window,
            padding=padding,
            groups=channels,
        )
        - mu_xy
    )

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (
        (2.0 * mu_xy + c1)
        * (2.0 * sigma_xy + c2)
    )
    denominator = (
        (mu_x_sq + mu_y_sq + c1)
        * (sigma_x_sq + sigma_y_sq + c2)
    )

    ssim_map = numerator / torch.clamp(
        denominator,
        min=1e-12,
    )
    return ssim_map.mean()



@torch.no_grad()
def test_bicubic(
    data_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    align_corners: bool = False,
    antialias: bool = False,
    save_images: bool = True,
    save_bit_depth: int = 8,
) -> Dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sr_dir = output_dir / "sr"

    if save_images:
        sr_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    psnr_loss = Loss_PSNR().to(device)
    ssim_loss = SSIM().to(device)

    for index, batch in enumerate(data_loader):
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)

        names = batch["name"]
        if isinstance(names, (list, tuple)):
            name = str(names[0])
        else:
            name = str(names)

        output = F.interpolate(
            lr,
            size=hr.shape[-2:],
            mode="bicubic",
            align_corners=align_corners,
            antialias=antialias,
        ).clamp(0.0, 1.0)

        psnr = psnr_loss(output, hr).item()
        ssim = ssim_loss(output, hr).item()

        psnr_meter.update(psnr)
        ssim_meter.update(ssim)

        rows.append({
            "index": index,
            "name": name,
            "psnr": psnr,
            "ssim": ssim,
        })

        if save_images:
            save_name = f"{Path(name).stem}_bicubic.png"
            save_gray_tensor(
                output[0],
                sr_dir / save_name,
                bit_depth=save_bit_depth,
            )

        print(
            f"[{index + 1:04d}/{len(data_loader):04d}] "
            f"{name} | PSNR={psnr:.4f}, SSIM={ssim:.4f}"
        )

    avg_psnr = float(psnr_meter.avg)
    avg_ssim = float(ssim_meter.avg)

    summary = {
        "method": "bicubic",
        "num_images": len(rows),
        "avg_psnr": avg_psnr,
        "avg_ssim": avg_ssim,
        "align_corners": bool(align_corners),
        "antialias": bool(antialias),
    }

    csv_path = output_dir / "per_image_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["index", "name", "psnr", "ssim"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 64)
    print(
        f"Bicubic Avg PSNR={avg_psnr:.4f}, "
        f"Avg SSIM={avg_ssim:.4f}, "
        f"N={len(rows)}"
    )
    print(f"结果目录：{output_dir}")

    return summary


# ============================================================
# 5. 命令行
# ============================================================

def str_to_bool(value: str) -> bool:
    value = value.lower().strip()

    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False

    raise argparse.ArgumentTypeError(
        f"无法转换为布尔值：{value}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bicubic 红外超分辨率基线测试"
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="data/data1",
        help="数据根目录，例如 data 或 fixed_test/hard",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="数据划分名称",
    )
    parser.add_argument(
        "--upscale",
        type=int,
        default=4,
        help="超分倍率",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="bicubic_results_x4",
        help="测试结果目录",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="测试 batch size",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="DataLoader worker 数",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="运行设备",
    )
    parser.add_argument(
        "--align-corners",
        type=str_to_bool,
        default=False,
        help="Bicubic align_corners",
    )
    parser.add_argument(
        "--antialias",
        type=str_to_bool,
        default=False,
        help="上采样通常设为 false",
    )
    parser.add_argument(
        "--save-images",
        type=str_to_bool,
        default=True,
        help="是否保存 Bicubic 图像",
    )
    parser.add_argument(
        "--save-bit-depth",
        type=int,
        default=8,
        choices=[8, 16],
        help="输出图像保存位深",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("请求使用 CUDA，但当前 CUDA 不可用")
        device = torch.device(args.device)

    print(f"Device: {device}")

    dataset = ThermalSRTestDataset(
        data_root=args.data_root,
        split=args.split,
        upscale=args.upscale,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    print(f"测试样本数：{len(dataset)}")

    test_bicubic(
        data_loader=loader,
        device=device,
        output_dir=Path(args.output_dir),
        align_corners=args.align_corners,
        antialias=args.antialias,
        save_images=args.save_images,
        save_bit_depth=args.save_bit_depth,
    )


if __name__ == "__main__":
    main()
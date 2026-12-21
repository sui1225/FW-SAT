from __future__ import annotations
import argparse
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


MisalignLevel = Literal["easy", "medium", "hard", "mixed"]
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class MisalignmentConfig:

    tx_range: Tuple[float, float]
    ty_range: Tuple[float, float]
    angle_range: Tuple[float, float]
    scale_range: Tuple[float, float]
    shear_range: Tuple[float, float]
    elastic_alpha: float
    elastic_sigma: float

MISALIGN_PRESETS: Dict[str, MisalignmentConfig] = {
    "easy": MisalignmentConfig(tx_range=(-2.0, 2.0),ty_range=(-2.0, 2.0),angle_range=(-1.0, 1.0),scale_range=(0.98, 1.02),shear_range=(-0.01, 0.01),elastic_alpha=1.0,elastic_sigma=10.0,),
    "medium": MisalignmentConfig(tx_range=(-4.0, 4.0),ty_range=(-4.0, 4.0),angle_range=(-2.0, 2.0),scale_range=(0.95, 1.05),shear_range=(-0.03, 0.03),elastic_alpha=2.0,elastic_sigma=14.0,),
    "hard": MisalignmentConfig(tx_range=(-8.0, 8.0),ty_range=(-8.0, 8.0),angle_range=(-3.0, 3.0),scale_range=(0.90, 1.10),shear_range=(-0.05, 0.05),elastic_alpha=3.0,elastic_sigma=18.0,),
}

def set_global_seed(seed: int) -> None:
    """设置 Python、NumPy 和 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
def list_image_keys(folder: Union[str, Path]) -> List[str]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"图像目录不存在：{folder}")
    keys = sorted(
        path.name
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not keys:
        raise RuntimeError(f"目录中没有找到支持的图像：{folder}")
    return keys

def thermal_to_visible_name(thermal_name: str) -> str:
    if "_th." in thermal_name:
        return thermal_name.replace("_th.", "_vis.")
    if "_thermal." in thermal_name:
        return thermal_name.replace("_thermal.", "_visible.")
    return thermal_name

def read_thermal(path: Union[str, Path]) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"红外图像不存在：{path}")

    with Image.open(path) as image:
        array = np.asarray(image)

    if array.ndim == 3:
        array = array[..., 0]

    if array.ndim != 2:
        raise ValueError(f"无法解析红外图像形状：{path}, shape={array.shape}")

    return np.ascontiguousarray(array)

def read_visible(path: Union[str, Path]) -> np.ndarray:
    """读取可见光图像为 H×W×3 RGB 数组。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"可见光图像不存在：{path}")

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))

    return np.ascontiguousarray(array)

def normalize_image(image: np.ndarray) -> np.ndarray:
    if np.issubdtype(image.dtype, np.integer):
        denominator = float(np.iinfo(image.dtype).max)
        return image.astype(np.float32) / denominator

    image = image.astype(np.float32)
    if image.size == 0:
        return image

    max_value = float(np.nanmax(image))
    if max_value <= 1.0:
        return np.clip(image, 0.0, 1.0)
    if max_value <= 255.0:
        return np.clip(image / 255.0, 0.0, 1.0)
    return np.clip(image / 65535.0, 0.0, 1.0)

def thermal_to_tensor(image: np.ndarray) -> torch.Tensor:
    image = normalize_image(image)
    image = np.ascontiguousarray(image[None, ...])
    return torch.from_numpy(image).float()

def visible_to_tensor(image: np.ndarray) -> torch.Tensor:
    image = normalize_image(image)
    image = np.transpose(image, (2, 0, 1))
    image = np.ascontiguousarray(image)
    return torch.from_numpy(image).float()

def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    mask = (mask > 0.5).astype(np.float32)
    mask = np.ascontiguousarray(mask[None, ...])
    return torch.from_numpy(mask).float()

def joint_augment(
    lr_ir: np.ndarray,
    hr_ir: np.ndarray,
    vis: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rotate_k = rng.randint(0, 3)
    if rotate_k:
        lr_ir = np.rot90(lr_ir, k=rotate_k)
        hr_ir = np.rot90(hr_ir, k=rotate_k)
        vis = np.rot90(vis, k=rotate_k)

    if rng.random() < 0.5:
        lr_ir = np.flip(lr_ir, axis=0)
        hr_ir = np.flip(hr_ir, axis=0)
        vis = np.flip(vis, axis=0)

    if rng.random() < 0.5:
        lr_ir = np.flip(lr_ir, axis=1)
        hr_ir = np.flip(hr_ir, axis=1)
        vis = np.flip(vis, axis=1)

    return (
        np.ascontiguousarray(lr_ir),
        np.ascontiguousarray(hr_ir),
        np.ascontiguousarray(vis),
    )

def choose_misalignment_config(
    level: MisalignLevel,
    rng: random.Random,
) -> Tuple[str, MisalignmentConfig]:
    if level == "mixed":
        chosen_level = rng.choice(["easy", "medium", "hard"])
    else:
        chosen_level = level

    if chosen_level not in MISALIGN_PRESETS:
        raise ValueError(
            f"未知错位等级：{level}；可选 easy、medium、hard、mixed"
        )
    return chosen_level, MISALIGN_PRESETS[chosen_level]

def _translation_matrix(tx: float, ty: float) -> np.ndarray:
    return np.array(
        [[1.0, 0.0, tx],
         [0.0, 1.0, ty],
         [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

def build_affine_matrix(
    height: int,
    width: int,
    config: MisalignmentConfig,
    rng: random.Random,
) -> Tuple[np.ndarray, Dict[str, float]]:
    tx = rng.uniform(*config.tx_range)
    ty = rng.uniform(*config.ty_range)
    angle = rng.uniform(*config.angle_range)
    scale = rng.uniform(*config.scale_range)
    shear = rng.uniform(*config.shear_range)

    angle_rad = np.deg2rad(angle)
    cos_value = float(np.cos(angle_rad) * scale)
    sin_value = float(np.sin(angle_rad) * scale)

    rotate_scale = np.array(
        [[cos_value, -sin_value, 0.0],[sin_value,  cos_value, 0.0],[0.0,        0.0,       1.0]],dtype=np.float32,)
    shear_matrix = np.array([[1.0, shear, 0.0],[0.0, 1.0,   0.0],[0.0, 0.0,   1.0]],dtype=np.float32,)
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0

    to_origin = _translation_matrix(-center_x, -center_y)
    to_center = _translation_matrix(center_x, center_y)
    translation = _translation_matrix(tx, ty)

    matrix_3x3 = (
        translation
        @ to_center
        @ shear_matrix
        @ rotate_scale
        @ to_origin
    )
    matrix_2x3 = matrix_3x3[:2].astype(np.float32)
    meta = {
        "tx": float(tx),
        "ty": float(ty),
        "angle": float(angle),
        "scale": float(scale),
        "shear": float(shear),
    }
    return matrix_2x3, meta

def apply_affine(
    image: np.ndarray,
    matrix: np.ndarray,
    interpolation: int,
    border_mode: int,
    border_value: Union[int, float, Tuple[int, int, int]] = 0,
) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.warpAffine(
        image,
        matrix,
        dsize=(width, height),
        flags=interpolation,
        borderMode=border_mode,
        borderValue=border_value,
    )

def make_elastic_displacement(
    height: int,
    width: int,
    alpha: float,
    sigma: float,
    np_rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    dx = np_rng.standard_normal((height, width)).astype(np.float32)
    dy = np_rng.standard_normal((height, width)).astype(np.float32)

    dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=sigma, sigmaY=sigma)
    dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=sigma, sigmaY=sigma)

    dx /= np.max(np.abs(dx)) + 1e-6
    dy /= np.max(np.abs(dy)) + 1e-6

    dx *= float(alpha)
    dy *= float(alpha)
    return dx.astype(np.float32), dy.astype(np.float32)
def apply_elastic(
    image: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    interpolation: int,
    border_mode: int,
    border_value: Union[int, float, Tuple[int, int, int]] = 0,
) -> np.ndarray:
    height, width = image.shape[:2]

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    map_x = grid_x + dx
    map_y = grid_y + dy

    return cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=border_mode,
        borderValue=border_value,
    )

def generate_unaligned_visible(
    vis_aligned: np.ndarray,
    level: MisalignLevel,
    rng: random.Random,
    np_rng: np.random.Generator,
    use_affine: bool = True,
    use_elastic: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    height, width = vis_aligned.shape[:2]
    chosen_level, config = choose_misalignment_config(level, rng)

    vis_output = vis_aligned.copy()
    valid_mask = np.ones((height, width), dtype=np.float32)

    if use_affine:
        affine_matrix, affine_meta = build_affine_matrix(
            height=height,
            width=width,
            config=config,
            rng=rng,
        )
        vis_output = apply_affine(
            vis_output,
            affine_matrix,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
        )
        valid_mask = apply_affine(
            valid_mask,
            affine_matrix,
            interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
            border_value=0,
        )
    else:
        affine_matrix = np.eye(3, dtype=np.float32)[:2]
        affine_meta = {
            "tx": 0.0,
            "ty": 0.0,
            "angle": 0.0,
            "scale": 1.0,
            "shear": 0.0,
        }

    if use_elastic and config.elastic_alpha > 0.0:
        dx, dy = make_elastic_displacement(
            height=height,
            width=width,
            alpha=config.elastic_alpha,
            sigma=config.elastic_sigma,
            np_rng=np_rng,
        )
        vis_output = apply_elastic(
            vis_output,
            dx,
            dy,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
        )
        valid_mask = apply_elastic(
            valid_mask,
            dx,
            dy,
            interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
            border_value=0,
        )
    else:
        dx = np.zeros((height, width), dtype=np.float32)
        dy = np.zeros((height, width), dtype=np.float32)

    valid_mask = (valid_mask > 0.5).astype(np.float32)

    meta: Dict[str, object] = {
        "level": chosen_level,
        "affine": affine_meta,
        "affine_matrix": affine_matrix.tolist(),
        "elastic_alpha": float(
            config.elastic_alpha if use_elastic else 0.0
        ),
        "elastic_sigma": float(
            config.elastic_sigma if use_elastic else 0.0
        ),
        "elastic_dx_abs_max": float(np.max(np.abs(dx))),
        "elastic_dy_abs_max": float(np.max(np.abs(dy))),
    }

    return (
        np.ascontiguousarray(vis_output),
        np.ascontiguousarray(valid_mask),
        meta,
    )

class _RGBTBaseDataset(Dataset):
    def _visible_path(
        self,
        thermal_key: str,
        visible_dir: Union[str, Path],
    ) -> Path:
        visible_name = thermal_to_visible_name(thermal_key)
        visible_path = Path(visible_dir) / visible_name

        if not visible_path.is_file():
            raise FileNotFoundError(
                "无法找到对应可见光图像：\n"
                f"  thermal key: {thermal_key}\n"
                f"  expected visible: {visible_path}"
            )
        return visible_path

    @staticmethod
    def _validate_triplet(
        lr_ir: np.ndarray,
        hr_ir: np.ndarray,
        vis: np.ndarray,
        upscale: int,
        key: str,
    ) -> None:
        lr_height, lr_width = lr_ir.shape[:2]
        hr_height, hr_width = hr_ir.shape[:2]

        expected_hr_height = lr_height * upscale
        expected_hr_width = lr_width * upscale

        if (
            hr_height != expected_hr_height
            or hr_width != expected_hr_width
        ):
            raise ValueError(
                f"{key} 的 LR/HR 尺寸与倍率不一致："
                f"LR={lr_ir.shape[:2]}, HR={hr_ir.shape[:2]}, "
                f"upscale={upscale}, expected HR="
                f"({expected_hr_height}, {expected_hr_width})"
            )

        if vis.shape[:2] != hr_ir.shape[:2]:
            raise ValueError(
                f"{key} 的 VIS 与 HR-IR 尺寸不一致："
                f"VIS={vis.shape[:2]}, HR-IR={hr_ir.shape[:2]}"
            )

class RandomTrainDataset(_RGBTBaseDataset):
    def __init__(
        self,
        crop_size: int,
        augment: bool = True,
        dbg: bool = False,
        upscale: int = 4,
        misalign_level: MisalignLevel = "mixed",
        misalign_probability: float = 1.0,
        use_affine: bool = True,
        use_elastic: bool = True,
        return_dict: bool = False,
        preload: bool = False,
        samples_per_image: int = 1,
        data_root: Union[str, Path] = "data1/data1",
    ):
        super().__init__()

        if crop_size <= 0:
            raise ValueError("crop_size 必须大于 0")
        if upscale <= 0:
            raise ValueError("upscale 必须大于 0")
        if samples_per_image <= 0:
            raise ValueError("samples_per_image 必须大于 0")
        if not 0.0 <= misalign_probability <= 1.0:
            raise ValueError("misalign_probability 必须位于 [0,1]")

        data_root = Path(data_root)
        self.HR_vis_dir = data_root / "visible" / "train"
        self.HR_thermal_dir = data_root / "infrared" / "train" / "GT"
        self.LR_thermal_dir = (data_root / "infrared" / "train" / f"LR_x{upscale}")
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        self.dbg = bool(dbg)
        self.upscale = int(upscale)
        self.misalign_level = misalign_level
        self.misalign_probability = float(misalign_probability)
        self.use_affine = bool(use_affine)
        self.use_elastic = bool(use_elastic)
        self.return_dict = bool(return_dict)
        self.preload = bool(preload)
        self.samples_per_image = int(samples_per_image)

        self.keys = list_image_keys(self.HR_thermal_dir)

        self.hr_images: List[np.ndarray] = []
        self.vis_images: List[np.ndarray] = []
        self.lr_images: List[np.ndarray] = []

        for key in self.keys:
            lr_path = self.LR_thermal_dir / key
            if not lr_path.is_file():
                raise FileNotFoundError(f"缺少对应 LR 红外：{lr_path}")
            self._visible_path(key, self.HR_vis_dir)

        if self.preload:
            for key in self.keys:
                hr_ir, vis, lr_ir = self._load_triplet(key)
                self.hr_images.append(hr_ir)
                self.vis_images.append(vis)
                self.lr_images.append(lr_ir)
    def _load_triplet(
        self,
        key: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        hr_path = self.HR_thermal_dir / key
        lr_path = self.LR_thermal_dir / key
        vis_path = self._visible_path(key, self.HR_vis_dir)

        hr_ir = read_thermal(hr_path)
        lr_ir = read_thermal(lr_path)
        vis = read_visible(vis_path)

        self._validate_triplet(
            lr_ir=lr_ir,
            hr_ir=hr_ir,
            vis=vis,
            upscale=self.upscale,
            key=key,
        )
        return hr_ir, vis, lr_ir

    def __len__(self) -> int:
        return len(self.keys) * self.samples_per_image

    def __getitem__(self, index: int):
        base_index = index % len(self.keys)
        key = self.keys[base_index]

        if self.preload:
            hr_ir = self.hr_images[base_index]
            vis = self.vis_images[base_index]
            lr_ir = self.lr_images[base_index]
        else:
            hr_ir, vis, lr_ir = self._load_triplet(key)
        lr_height, lr_width = lr_ir.shape[:2]

        if (
            lr_height < self.crop_size
            or lr_width < self.crop_size
        ):
            raise ValueError(
                f"{key} 的 LR 尺寸 {lr_ir.shape[:2]} "
                f"小于 crop_size={self.crop_size}"
            )

        top_lr = random.randint(0, lr_height - self.crop_size)
        left_lr = random.randint(0, lr_width - self.crop_size)

        hr_patch_size = self.crop_size * self.upscale
        top_hr = top_lr * self.upscale
        left_hr = left_lr * self.upscale

        crop_lr = lr_ir[
            top_lr:top_lr + self.crop_size,
            left_lr:left_lr + self.crop_size,
        ]
        crop_hr = hr_ir[
            top_hr:top_hr + hr_patch_size,
            left_hr:left_hr + hr_patch_size,
        ]
        crop_vis_aligned = vis[
            top_hr:top_hr + hr_patch_size,
            left_hr:left_hr + hr_patch_size,
            :,
        ]

        expected_hr_shape = (hr_patch_size, hr_patch_size)
        if crop_hr.shape[:2] != expected_hr_shape:
            raise RuntimeError(
                f"{key} 的 HR patch 尺寸异常："
                f"{crop_hr.shape[:2]} != {expected_hr_shape}"
            )
        if crop_vis_aligned.shape[:2] != expected_hr_shape:
            raise RuntimeError(
                f"{key} 的 VIS patch 尺寸异常："
                f"{crop_vis_aligned.shape[:2]} != {expected_hr_shape}"
            )

        if self.augment:
            crop_lr, crop_hr, crop_vis_aligned = joint_augment(
                lr_ir=crop_lr,
                hr_ir=crop_hr,
                vis=crop_vis_aligned,
                rng=random,
            )

        if random.random() < self.misalign_probability:
            np_seed = random.randint(0, 2**32 - 1)
            np_rng = np.random.default_rng(np_seed)

            crop_vis_unaligned, valid_mask, meta = (
                generate_unaligned_visible(
                    vis_aligned=crop_vis_aligned,
                    level=self.misalign_level,
                    rng=random,
                    np_rng=np_rng,
                    use_affine=self.use_affine,
                    use_elastic=self.use_elastic,
                )
            )
        else:
            crop_vis_unaligned = crop_vis_aligned.copy()
            valid_mask = np.ones(expected_hr_shape, dtype=np.float32)
            meta = {
                "level": "aligned",
                "affine": {
                    "tx": 0.0,
                    "ty": 0.0,
                    "angle": 0.0,
                    "scale": 1.0,
                    "shear": 0.0,
                },
                "affine_matrix": np.eye(3, dtype=np.float32)[:2].tolist(),
                "elastic_alpha": 0.0,
                "elastic_sigma": 0.0,
                "elastic_dx_abs_max": 0.0,
                "elastic_dy_abs_max": 0.0,
            }
        crop_lr_tensor = thermal_to_tensor(crop_lr)
        crop_hr_tensor = thermal_to_tensor(crop_hr)
        vis_aligned_tensor = visible_to_tensor(crop_vis_aligned)
        vis_unaligned_tensor = visible_to_tensor(crop_vis_unaligned)
        valid_mask_tensor = mask_to_tensor(valid_mask)

        if self.return_dict:
            return {
                "name": key,
                "ir_lr": crop_lr_tensor,
                "vis_unaligned": vis_unaligned_tensor,
                "ir_hr": crop_hr_tensor,
                "vis_aligned": vis_aligned_tensor,
                "valid_mask": valid_mask_tensor,
                "meta": meta,
            }

        # 保持原项目训练接口不变。
        return (
            crop_lr_tensor,
            vis_unaligned_tensor,
            crop_hr_tensor,
        )


class ValidDataset(_RGBTBaseDataset):
    def __init__(
        self,
        upscale: int = 4,
        misalign_level: Optional[MisalignLevel] = None,
        use_affine: bool = True,
        use_elastic: bool = True,
        seed: int = 2026,
        return_dict: bool = False,
        data_root: Union[str, Path] = "data",
    ):
        super().__init__()

        data_root = Path(data_root)

        self.HR_vis_dir = data_root / "visible" / "val"
        self.HR_thermal_dir = data_root / "infrared" / "val" / "GT"
        self.LR_thermal_dir = (
            data_root / "infrared" / "val" / f"LR_x{upscale}"
        )

        self.upscale = int(upscale)
        self.misalign_level = misalign_level
        self.use_affine = bool(use_affine)
        self.use_elastic = bool(use_elastic)
        self.seed = int(seed)
        self.return_dict = bool(return_dict)

        self.keys = list_image_keys(self.HR_thermal_dir)

        for key in self.keys:
            lr_path = self.LR_thermal_dir / key
            if not lr_path.is_file():
                raise FileNotFoundError(f"缺少对应 LR 红外：{lr_path}")
            self._visible_path(key, self.HR_vis_dir)

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int):
        key = self.keys[index]

        hr_path = self.HR_thermal_dir / key
        lr_path = self.LR_thermal_dir / key
        vis_path = self._visible_path(key, self.HR_vis_dir)

        hr_ir = read_thermal(hr_path)
        lr_ir = read_thermal(lr_path)
        vis_aligned = read_visible(vis_path)

        self._validate_triplet(
            lr_ir=lr_ir,
            hr_ir=hr_ir,
            vis=vis_aligned,
            upscale=self.upscale,
            key=key,
        )

        if self.misalign_level is None:
            vis_unaligned = vis_aligned.copy()
            valid_mask = np.ones(hr_ir.shape[:2], dtype=np.float32)
            meta: Dict[str, object] = {
                "level": "aligned",
                "affine": {
                    "tx": 0.0,
                    "ty": 0.0,
                    "angle": 0.0,
                    "scale": 1.0,
                    "shear": 0.0,
                },
                "affine_matrix": np.eye(
                    3, dtype=np.float32
                )[:2].tolist(),
                "elastic_alpha": 0.0,
                "elastic_sigma": 0.0,
                "elastic_dx_abs_max": 0.0,
                "elastic_dy_abs_max": 0.0,
            }
        else:
            # 使用局部 RNG，不修改训练或主进程全局随机状态。
            local_seed = self.seed + index
            rng = random.Random(local_seed)
            np_rng = np.random.default_rng(local_seed)

            vis_unaligned, valid_mask, meta = (
                generate_unaligned_visible(
                    vis_aligned=vis_aligned,
                    level=self.misalign_level,
                    rng=rng,
                    np_rng=np_rng,
                    use_affine=self.use_affine,
                    use_elastic=self.use_elastic,
                )
            )

        lr_tensor = thermal_to_tensor(lr_ir)
        hr_tensor = thermal_to_tensor(hr_ir)
        vis_aligned_tensor = visible_to_tensor(vis_aligned)
        vis_unaligned_tensor = visible_to_tensor(vis_unaligned)
        valid_mask_tensor = mask_to_tensor(valid_mask)

        if self.return_dict:
            return {
                "name": key,
                "ir_lr": lr_tensor,
                "vis_unaligned": vis_unaligned_tensor,
                "ir_hr": hr_tensor,
                "vis_aligned": vis_aligned_tensor,
                "valid_mask": valid_mask_tensor,
                "meta": meta,
            }

        return lr_tensor, vis_unaligned_tensor, hr_tensor

def build_train_loader(
    crop_size: int,
    batch_size: int = 8,
    num_workers: int = 4,
    upscale: int = 4,
    augment: bool = True,
    misalign_level: MisalignLevel = "mixed",
    misalign_probability: float = 1.0,
    use_affine: bool = True,
    use_elastic: bool = True,
    preload: bool = False,
    samples_per_image: int = 1,
    return_dict: bool = False,
    data_root: Union[str, Path] = "data",
    seed: int = 2026,
) -> DataLoader:
    set_global_seed(seed)

    dataset = RandomTrainDataset(
        crop_size=crop_size,
        augment=augment,
        upscale=upscale,
        misalign_level=misalign_level,
        misalign_probability=misalign_probability,
        use_affine=use_affine,
        use_elastic=use_elastic,
        return_dict=return_dict,
        preload=preload,
        samples_per_image=samples_per_image,
        data_root=data_root,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=(num_workers > 0),
    )


def build_valid_loader(
    batch_size: int = 1,
    num_workers: int = 2,
    upscale: int = 4,
    misalign_level: Optional[MisalignLevel] = None,
    use_affine: bool = True,
    use_elastic: bool = True,
    return_dict: bool = False,
    data_root: Union[str, Path] = "data",
    seed: int = 2026,
) -> DataLoader:
    dataset = ValidDataset(
        upscale=upscale,
        misalign_level=misalign_level,
        use_affine=use_affine,
        use_elastic=use_elastic,
        seed=seed,
        return_dict=return_dict,
        data_root=data_root,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=seed_worker,
        persistent_workers=(num_workers > 0),
    )

def main() -> None:
    parser = argparse.ArgumentParser(
        description="检查在线未配准 RGB-T 数据加载器"
    )
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument(
        "--crop-size",
        type=int,
        default=64,
        help="LR 红外 patch 边长",
    )
    parser.add_argument(
        "--misalign-level",
        type=str,
        default="mixed",
        choices=["easy", "medium", "hard", "mixed"],
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--preload",
        action="store_true",
        help="预加载训练图像到内存",
    )
    args = parser.parse_args()

    train_loader = build_train_loader(
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        upscale=args.upscale,
        misalign_level=args.misalign_level,
        return_dict=True,
        preload=args.preload,
        data_root=args.data_root,
        seed=args.seed,
    )

    batch = next(iter(train_loader))

    print("训练批次检查：")
    print("  ir_lr:", tuple(batch["ir_lr"].shape))
    print("  vis_unaligned:", tuple(batch["vis_unaligned"].shape))
    print("  ir_hr:", tuple(batch["ir_hr"].shape))
    print("  vis_aligned:", tuple(batch["vis_aligned"].shape))
    print("  valid_mask:", tuple(batch["valid_mask"].shape))
    print("  name:", batch["name"])

    # 检查固定 hard 验证。
    valid_loader = build_valid_loader(
        batch_size=1,
        num_workers=args.num_workers,
        upscale=args.upscale,
        misalign_level="hard",
        return_dict=True,
        data_root=args.data_root,
        seed=args.seed,
    )

    valid_batch = next(iter(valid_loader))
    print("\n验证批次检查：")
    print("  ir_lr:", tuple(valid_batch["ir_lr"].shape))
    print("  vis_unaligned:", tuple(valid_batch["vis_unaligned"].shape))
    print("  ir_hr:", tuple(valid_batch["ir_hr"].shape))
    print("  valid_mask:", tuple(valid_batch["valid_mask"].shape))


if __name__ == "__main__":
    main()
from __future__ import annotations

import datetime
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataloader2 import RandomTrainDataset,ValidDataset,seed_worker
from utils import AverageMeter,HighFrequencyLoss,Loss_PSNR,VGGPerceptualLoss
from pytorch_ssim import SSIM
from ugsr.model import UGIR
try:
    import swanlab
except ImportError:
    swanlab = None

TensorOrOutputs = Union[torch.Tensor,Sequence[torch.Tensor],Mapping[str, torch.Tensor],]


def set_random_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(config_path: str = "option.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"配置文件内容必须为字典：{config_path}")
    return config

def setup_environment(config: Dict, config_path: str) -> None:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    gpu_id = str(config.get("gpu_id", "1"))
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    output_dir = Path(config["outf"])
    output_dir.mkdir(parents=True, exist_ok=True)
    config_src = Path(config_path)
    if config_src.is_file():
        shutil.copy2(config_src, output_dir / config_src.name)

def initialize_tensorboard(output_dir: str) -> SummaryWriter:
    tensorboard_dir = Path(output_dir) / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(str(tensorboard_dir))

def initialize_swanlab(config: Dict) -> bool:
    enabled = bool(config.get("swanlab_enabled", False))
    if not enabled:
        return False
    if swanlab is None:
        print("警告：未安装 swanlab，已跳过 SwanLab 日志。")
        return False
    api_key = os.environ.get("SWANLAB_API_KEY", "b4xwxClvNtSaeZjzLWnBW").strip()
    if not api_key:
        print("警告：swanlab_enabled=true，但未设置环境变量 "
            "SWANLAB_API_KEY，已跳过 SwanLab 日志。")
        return False
    swanlab.login(api_key='b4xwxClvNtSaeZjzLWnBW')
    swanlab.init(project=str(config.get("swanlab_project", "achieve")),config=config,)
    return True

def _normalize_val_levels(config: Dict) -> Tuple[str, ...]:
    levels = config.get("val_misalign_levels")
    if levels is None:
        levels = [config.get("val_misalign_level", "hard")]
    elif isinstance(levels, str):
        levels = [levels]
    normalized = []
    for level in levels:
        if level is None:
            normalized.append("aligned")
            continue
        level = str(level).lower()
        if level not in {"aligned", "easy", "medium", "hard"}:
            raise ValueError(
                "val_misalign_levels 只能包含 "
                "aligned/easy/medium/hard"
            )
        if level not in normalized:
            normalized.append(level)
    if not normalized:
        normalized = ["hard"]
    return tuple(normalized)

def load_datasets(
    config: Dict,
) -> Tuple[DataLoader, Dict[str, DataLoader]]:
    data_root = str(config.get("data_root", "data/data1"))
    upscale = int(config["upscale_factor"])
    batch_size = int(config["batch_size"])
    seed = int(config.get("seed", 42))
    train_num_workers = int(config.get("train_num_workers", 4))
    val_num_workers = int(config.get("val_num_workers", 4))
    train_data = RandomTrainDataset(crop_size=int(config["patch_size"]),augment=bool(config.get("augment", True)),dbg=bool(config.get("debug", False)),
                                    upscale=upscale,misalign_level=str(config.get("train_misalign_level", "mixed")),misalign_probability=float(config.get("train_misalign_probability", 1.0)),use_affine=bool(config.get("train_use_affine", True)),
                                    use_elastic=bool(config.get("train_use_elastic", True)),samples_per_image=int(config.get("samples_per_image", 1)),return_dict=False,preload=bool(config.get("preload_train_data", True)),data_root=data_root,)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(dataset=train_data,batch_size=batch_size,shuffle=True,num_workers=train_num_workers,pin_memory=torch.cuda.is_available(),
                              drop_last=True,worker_init_fn=seed_worker,generator=generator,persistent_workers=train_num_workers > 0,)
    val_loaders: Dict[str, DataLoader] = {}
    for level in _normalize_val_levels(config):
        dataset_level = None if level == "aligned" else level
        val_data = ValidDataset(upscale=upscale,misalign_level=dataset_level,use_affine=bool(config.get("val_use_affine", True)),use_elastic=bool(config.get("val_use_elastic", True)),seed=int(config.get("val_seed", 2026)),return_dict=False,data_root=data_root,)
        val_loaders[level] = DataLoader(dataset=val_data,batch_size=1,shuffle=False,num_workers=val_num_workers,pin_memory=torch.cuda.is_available(),worker_init_fn=seed_worker,persistent_workers=val_num_workers > 0,)
    print(
        f"训练样本数：{len(train_data)}；"
        f"训练错位：{config.get('train_misalign_level', 'mixed')}；"
        f"验证等级：{list(val_loaders.keys())}"
    )
    return train_loader, val_loaders

# ============================================================
# 3. 模型、输出解析与 checkpoint
# ============================================================

def initialize_model(device: torch.device) -> nn.Module:
    model = UGIR().to(device)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    return model


def extract_final_output(outputs: TensorOrOutputs) -> torch.Tensor:
    if torch.is_tensor(outputs):
        return outputs

    if isinstance(outputs, Mapping):
        for key in ("output", "sr", "pred", "prediction"):
            value = outputs.get(key)
            if torch.is_tensor(value):
                return value
        tensor_values = [value for value in outputs.values() if torch.is_tensor(value)]
        if tensor_values:
            return tensor_values[-1]
        raise TypeError("模型输出字典中没有 Tensor。")
    if isinstance(outputs, (tuple, list)):
        tensor_values = [value for value in outputs if torch.is_tensor(value)]
        if not tensor_values:
            raise TypeError("模型输出 tuple/list 中没有 Tensor。")
        # 兼容原模型的 (ms_output, output)。
        return tensor_values[-1]
    raise TypeError(f"不支持的模型输出类型：{type(outputs)}")

def _strip_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> Dict:
    return {
        key[7:] if key.startswith("module.") else key: value for key, value in state_dict.items()}

def _add_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> Dict:
    return {key if key.startswith("module.") else f"module.{key}": value for key, value in state_dict.items()}

def load_model_state_flexible(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
) -> None:
    """兼容单卡与 DataParallel 之间的参数前缀差异。"""
    try:
        model.load_state_dict(state_dict, strict=True)
        return
    except RuntimeError:
        pass
    model_is_parallel = isinstance(model, nn.DataParallel)
    adapted = (
        _add_module_prefix(state_dict)
        if model_is_parallel
        else _strip_module_prefix(state_dict)
    )
    model.load_state_dict(adapted, strict=True)

def optimizer_to_device(
    optimizer: optim.Optimizer,
    device: torch.device,
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    resume_file: Optional[str],
    device: torch.device,
) -> Tuple[int, int, float, float]:
    if not resume_file:
        return 0, 0, 0.0, 0.0

    if not os.path.isfile(resume_file):
        print(f"未找到 checkpoint：{resume_file}，从头训练。")
        return 0, 0, 0.0, 0.0

    print(f"=> Loading checkpoint '{resume_file}'")
    checkpoint = torch.load(
        resume_file,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, Mapping) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        # 兼容仅保存 model.state_dict() 的权重文件。
        state_dict = checkpoint

    load_model_state_flexible(model, state_dict)

    if isinstance(checkpoint, Mapping):
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            optimizer_to_device(optimizer, device)

        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

        epoch = int(checkpoint.get("epoch", 0))
        iteration = int(checkpoint.get("iter", checkpoint.get("iteration", 0)))
        best_psnr = float(checkpoint.get("best_psnr", 0.0))
        best_ssim = float(checkpoint.get("best_ssim", 0.0))
    else:
        epoch, iteration = 0, 0
        best_psnr, best_ssim = 0.0, 0.0

    print(
        f"=> Resume epoch={epoch}, iteration={iteration}, "
        f"best_psnr={best_psnr:.4f}, best_ssim={best_ssim:.4f}"
    )
    return epoch, iteration, best_psnr, best_ssim


def save_training_checkpoint(
    output_dir: str,
    filename: str,
    epoch: int,
    iteration: int,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    best_psnr: float,
    best_ssim: float,
) -> str:
    save_path = os.path.join(output_dir, filename)
    state = {
        "epoch": epoch,
        "iter": iteration,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_psnr": float(best_psnr),
        "best_ssim": float(best_ssim),
    }
    torch.save(state, save_path)
    return save_path


# ============================================================
# 4. 验证
# ============================================================

@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion_psnr: nn.Module,
    criterion_ssim: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()

    losses_psnr = AverageMeter()
    losses_ssim = AverageMeter()

    for lr, rgb, hr in val_loader:
        lr = lr.to(device, non_blocking=True)
        rgb = rgb.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)

        outputs = model(lr,rgb)
        output = extract_final_output(outputs)
        output = output.clamp(0.0, 1.0)

        psnr = criterion_psnr(output, hr)
        ssim = criterion_ssim(output, hr)

        batch_size = int(hr.shape[0])
        losses_psnr.update(float(psnr.item()), batch_size)
        losses_ssim.update(float(ssim.item()), batch_size)

    return float(losses_psnr.avg), float(losses_ssim.avg)


@torch.no_grad()
def validate_all(
    model: nn.Module,
    val_loaders: Dict[str, DataLoader],
    criterion_psnr: nn.Module,
    criterion_ssim: nn.Module,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}

    for level, loader in val_loaders.items():
        psnr, ssim = validate(
            model=model,
            val_loader=loader,
            criterion_psnr=criterion_psnr,
            criterion_ssim=criterion_ssim,
            device=device,
        )
        results[level] = {"psnr": psnr, "ssim": ssim}

    return results


# ============================================================
# 5. 训练辅助
# ============================================================

def get_loss_weights(config: Dict) -> Dict[str, float]:
    nested = config.get("loss_weights", {})
    return {
        "l1": float(nested.get("l1", config.get("weight_l1", 7.0))),
        "ssim": float(
            nested.get("ssim", config.get("weight_ssim", 1.0))
        ),
        "perceptual": float(
            nested.get(
                "perceptual",
                config.get("weight_perceptual", 0.15),
            )
        ),
        "texture": float(
            nested.get("texture", config.get("weight_texture", 0.2))
        ),
    }


def format_validation_results(
    iteration: int,
    total_iterations: int,
    results: Dict[str, Dict[str, float]],
) -> str:
    parts = [f"[Validation {iteration}/{total_iterations}]"]
    for level, metrics in results.items():
        parts.append(
            f"{level}: PSNR={metrics['psnr']:.4f}, "
            f"SSIM={metrics['ssim']:.4f}"
        )
    return " | ".join(parts)


def log_validation(
    writer: SummaryWriter,
    swanlab_enabled: bool,
    results: Dict[str, Dict[str, float]],
    iteration: int,
) -> None:
    swan_data = {}
    for level, metrics in results.items():
        writer.add_scalar(
            f"Validation/{level}/PSNR",
            metrics["psnr"],
            iteration,
        )
        writer.add_scalar(
            f"Validation/{level}/SSIM",
            metrics["ssim"],
            iteration,
        )
        swan_data[f"Validation/{level}/PSNR"] = metrics["psnr"]
        swan_data[f"Validation/{level}/SSIM"] = metrics["ssim"]

    if swanlab_enabled:
        swanlab.log(swan_data, step=iteration)

def main(config_path: str = "option2.yaml") -> None:
    config = load_config(config_path)
    setup_environment(config, config_path)
    set_random_seed(int(config.get("seed", 42)))

    if not torch.cuda.is_available():
        raise RuntimeError(
            "当前训练脚本需要 CUDA，但 torch.cuda.is_available() 为 False。"
        )
    device = torch.device("cuda")
    output_dir = str(config["outf"])
    writer = initialize_tensorboard(output_dir)
    swanlab_enabled = initialize_swanlab(config)
    print("\nLoading dataset...")
    train_loader, val_loaders = load_datasets(config)
    print("\nInitializing losses...")
    criterion_l1 = nn.L1Loss().to(device)
    criterion_psnr = Loss_PSNR().to(device)
    criterion_ssim = SSIM().to(device)
    criterion_perceptual = VGGPerceptualLoss().to(device)
    criterion_texture = HighFrequencyLoss().to(device)
    loss_weights = get_loss_weights(config)
    print("\nInitializing model...")
    model = initialize_model(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=float(config["init_lr"]),
        betas=(0.9, 0.999),
    )
    iterations_per_epoch = int(config.get("iterations_per_epoch", 1000))
    end_epoch = int(config["end_epoch"])
    total_iterations = int(config.get("total_iterations",iterations_per_epoch * end_epoch,))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(total_iterations, 1),eta_min=float(config.get("min_lr", 1e-6)),)

    start_epoch, iteration, best_psnr, best_ssim = load_checkpoint(model=model,optimizer=optimizer,scheduler=scheduler,resume_file=config.get("resume_file"),device=device,)

    log_interval = max(int(config.get("log_interval", 100)), 1)
    val_interval = max(int(config.get("val_interval", iterations_per_epoch)),1,)
    save_after_iter = max(int(config.get("save_after_iter", 0)), 0)
    primary_val_level = str(config.get("primary_val_level",next(iter(val_loaders.keys())),)).lower()

    if primary_val_level not in val_loaders:
        raise ValueError(
            f"primary_val_level={primary_val_level} 不在验证集 "
            f"{list(val_loaders.keys())} 中。"
        )

    print(
        f"\nStart training: iteration={iteration}, "
        f"total_iterations={total_iterations}, "
        f"validation interval={val_interval}, "
        f"primary validation={primary_val_level}"
    )

    epoch = start_epoch
    prev_time = time.time()
    try:
        while iteration < total_iterations:
            epoch += 1
            model.train()
            losses = AverageMeter()
            losses_l1 = AverageMeter()
            losses_ssim = AverageMeter()
            losses_perceptual = AverageMeter()
            losses_texture = AverageMeter()
            for lr, rgb, hr in train_loader:
                if iteration >= total_iterations:
                    break
                lr = lr.to(device, non_blocking=True)
                rgb = rgb.to(device, non_blocking=True)
                hr = hr.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(lr,rgb)
                output = extract_final_output(outputs)
                l1_loss = criterion_l1(output, hr)
                ssim_loss = 1.0 - criterion_ssim(output, hr)
                perceptual_loss = criterion_perceptual(output, hr)
                texture_loss = criterion_texture(output, hr)
                loss = (loss_weights["l1"] * l1_loss+ loss_weights["ssim"] * ssim_loss+ loss_weights["perceptual"] * perceptual_loss+ loss_weights["texture"] * texture_loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"iteration={iteration + 1} 检测到非有限 loss："
                        f"{float(loss.detach().cpu())}"
                    )
                loss.backward()
                max_grad_norm = float(config.get("max_grad_norm", 0.0))
                if max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=max_grad_norm,
                    )
                optimizer.step()
                scheduler.step()
                iteration += 1
                batch_size = int(hr.shape[0])

                losses.update(float(loss.item()), batch_size)
                losses_l1.update(float(l1_loss.item()), batch_size)
                losses_ssim.update(float(ssim_loss.item()), batch_size)
                losses_perceptual.update(float(perceptual_loss.item()),batch_size,)
                losses_texture.update(float(texture_loss.item()),batch_size,)
                current_time = time.time()
                iter_time = current_time - prev_time
                prev_time = current_time
                iters_left = max(total_iterations - iteration, 0)
                time_left = datetime.timedelta(seconds=int(iters_left * iter_time))
                if iteration % log_interval == 0:
                    lr_now = optimizer.param_groups[0]["lr"]
                    print(
                        f"[Iter {iteration}/{total_iterations}] "
                        f"LR={lr_now:.9f} | "
                        f"Loss={losses.avg:.6f} | "
                        f"L1={losses_l1.avg:.6f} | "
                        f"SSIM-Loss={losses_ssim.avg:.6f} | "
                        f"Perceptual={losses_perceptual.avg:.6f} | "
                        f"Texture={losses_texture.avg:.6f} | "
                        f"ETA={time_left}"
                    )

                    writer.add_scalar(
                        "Train/Total_Loss", losses.avg, iteration
                    )
                    writer.add_scalar(
                        "Train/L1_Loss", losses_l1.avg, iteration
                    )
                    writer.add_scalar(
                        "Train/SSIM_Loss", losses_ssim.avg, iteration
                    )
                    writer.add_scalar(
                        "Train/Perceptual_Loss",
                        losses_perceptual.avg,
                        iteration,
                    )
                    writer.add_scalar(
                        "Train/Texture_Loss",
                        losses_texture.avg,
                        iteration,
                    )
                    writer.add_scalar(
                        "Train/Learning_Rate", lr_now, iteration
                    )

                    if swanlab_enabled:
                        swanlab.log(
                            {
                                "Train/Total_Loss": losses.avg,
                                "Train/L1_Loss": losses_l1.avg,
                                "Train/SSIM_Loss": losses_ssim.avg,
                                "Train/Perceptual_Loss":
                                    losses_perceptual.avg,
                                "Train/Texture_Loss":
                                    losses_texture.avg,
                                "Train/Learning_Rate": lr_now,
                            },
                            step=iteration,
                        )

                if (
                    iteration % val_interval == 0
                    or iteration == total_iterations
                ):
                    results = validate_all(
                        model=model,
                        val_loaders=val_loaders,
                        criterion_psnr=criterion_psnr,
                        criterion_ssim=criterion_ssim,
                        device=device,
                    )
                    print(
                        format_validation_results(
                            iteration,
                            total_iterations,
                            results,
                        )
                    )
                    log_validation(
                        writer=writer,
                        swanlab_enabled=swanlab_enabled,
                        results=results,
                        iteration=iteration,
                    )
                    primary_psnr = results[primary_val_level]["psnr"]
                    primary_ssim = results[primary_val_level]["ssim"]
                    # 每次验证都更新 latest，方便意外中断后恢复。
                    latest_path = save_training_checkpoint(output_dir=output_dir,filename="checkpoint_latest.pth",epoch=epoch,iteration=iteration,model=model,optimizer=optimizer,
                        scheduler=scheduler,
                        best_psnr=best_psnr,
                        best_ssim=best_ssim,
                    )
                    is_better = (
                        primary_psnr > best_psnr
                        or (
                            abs(primary_psnr - best_psnr) < 1e-12
                            and primary_ssim > best_ssim
                        )
                    )
                    if is_better and iteration >= save_after_iter:
                        best_psnr = primary_psnr
                        best_ssim = primary_ssim
                        best_path = save_training_checkpoint(output_dir=output_dir,filename="checkpoint_best.pth",epoch=epoch,iteration=iteration,model=model,optimizer=optimizer,scheduler=scheduler,best_psnr=best_psnr,best_ssim=best_ssim,)
                        print(f"保存最佳模型：{best_path} "f"({primary_val_level}: "f"PSNR={best_psnr:.4f}, "f"SSIM={best_ssim:.4f})")
                    else:
                        print(f"更新断点文件：{latest_path}")
                    model.train()
        final_model_path = os.path.join(output_dir,"unregister.pth",)
        torch.save(model.state_dict(), final_model_path)
        print(f"Final model saved to: {final_model_path}")
        print("Training complete.")
    finally:
        writer.close()

if __name__ == "__main__":
    main("option2.yaml")
import os
import shutil
import time
import datetime
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import random
import numpy as np

from dataloader import ValidDataset, RandomTrainDataset
from utils import AverageMeter, Loss_PSNR, save_checkpoint, VGGPerceptualLoss, HighFrequencyLoss
from pytorch_ssim import SSIM
from successsss import FW_SAT
import swanlab
from common import *


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path='option.yaml'):
    with open(config_path, 'r', encoding='utf-8') as config_file:
        return yaml.safe_load(config_file)


def setup_environment(config):
    os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config['gpu_id'])
    os.makedirs(config['outf'], exist_ok=True)

    config_dst = os.path.join(config['outf'], os.path.basename('option.yaml'))
    if os.path.exists('option.yaml'):
        shutil.copy2('option.yaml', config_dst)


def initialize_tensorboard(outf):
    return SummaryWriter(outf)


def load_datasets(config):
    """
    这里沿用你原始代码的数据集写法。
    如果你已经在 dataloader.py 里把路径改成新数据集，这里可以直接用。
    如果你的 RandomTrainDataset / ValidDataset 支持传 data_root，请自行补进去。
    """
    clip_dir = config.get('clip_features_dir', 'prior1/clip_features/')

    train_data = RandomTrainDataset(
        crop_size=config['patch_size'],
        upscale=config['upscale_factor'],
        clip_features_dir=clip_dir
    )

    val_data = ValidDataset(
        upscale=config['upscale_factor']
    )

    train_loader = DataLoader(
        dataset=train_data,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config.get('train_num_workers', 0),
        pin_memory=True
    )

    val_loader = DataLoader(
        dataset=val_data,
        batch_size=1,
        shuffle=False,
        num_workers=config.get('val_num_workers', 4),
        pin_memory=True
    )

    return train_loader, val_loader


def initialize_model():
    model = FW_SAT().cuda()
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    return model


def get_model_state_dict(model):
    return model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()


def load_pretrained_weights(model, pretrained_file, strict=False):
    """
    用于微调：只加载模型权重，不加载优化器状态
    支持：
    1. 直接保存的 state_dict
    2. 包含 'state_dict' 的 checkpoint
    """
    if not pretrained_file:
        print("=> No pretrained_file is provided, training from scratch.")
        return

    if not os.path.isfile(pretrained_file):
        print(f"=> Pretrained file not found: {pretrained_file}")
        return

    print(f"=> Loading pretrained weights from '{pretrained_file}'")
    checkpoint = torch.load(pretrained_file, map_location='cpu')

    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    model_is_dp = isinstance(model, nn.DataParallel)

    if model_is_dp:
        # 模型是 DataParallel，但权重可能不是
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                new_state_dict[k] = v
            else:
                new_state_dict["module." + k] = v
        state_dict = new_state_dict
    else:
        # 模型不是 DataParallel，但权重可能是
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        state_dict = new_state_dict

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)

    print("=> Pretrained weights loaded.")
    if not strict:
        if len(missing_keys) > 0:
            print(f"=> Missing keys: {len(missing_keys)}")
        if len(unexpected_keys) > 0:
            print(f"=> Unexpected keys: {len(unexpected_keys)}")


def freeze_partial_layers(model, freeze_keywords=None):
    """
    可选：冻结部分层
    freeze_keywords 例子：
    ['encoder', 'backbone']
    """
    if not freeze_keywords:
        print("=> No layers are frozen.")
        return

    real_model = model.module if isinstance(model, nn.DataParallel) else model

    frozen_count = 0
    total_count = 0
    for name, param in real_model.named_parameters():
        total_count += 1
        if any(keyword in name for keyword in freeze_keywords):
            param.requires_grad = False
            frozen_count += 1

    print(f"=> Frozen params groups: {frozen_count}/{total_count}")


def build_optimizer(model, config):
    params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(
        params,
        lr=float(config['init_lr']),
        betas=(0.9, 0.999)
    )
    return optimizer


def validate(model, val_loader, criterion_PSNR, criterion_SSIM):
    model.eval()
    losses_psnr = AverageMeter()
    losses_ssim = AverageMeter()

    for lr, rgb, hr, clip_feature in val_loader:
        lr = lr.cuda(non_blocking=True)
        rgb = rgb.cuda(non_blocking=True)
        hr = hr.cuda(non_blocking=True)
        clip_feature = clip_feature.cuda(non_blocking=True)

        with torch.no_grad():
            _, output = model(rgb, lr)

            loss_psnr = criterion_PSNR(output, hr)
            loss_ssim = criterion_SSIM(output, hr)

            losses_psnr.update(loss_psnr.data)
            losses_ssim.update(loss_ssim.data)

    return losses_psnr.avg, losses_ssim.avg


def main():
    config = load_config()
    setup_environment(config)
    set_random_seed(config.get('seed', 42))

    writer = initialize_tensorboard(config['outf'])

    if config.get('use_swanlab', False):
        swanlab.login(api_key=config.get("swanlab_api_key", ""))
        swanlab.init(project=config.get("swanlab_project", "finetune"), config=config)

    print("\nLoading dataset...")
    train_loader, val_loader = load_datasets(config)

    criterion_L1 = nn.L1Loss().cuda()
    criterion_PSNR = Loss_PSNR().cuda()
    criterion_SSIM = SSIM().cuda()
    criterion_Perceptual = VGGPerceptualLoss().cuda()
    criterion_texture = HighFrequencyLoss().cuda()

    model = initialize_model()

    # 可选：先冻结部分层
    freeze_keywords = config.get('freeze_keywords', None)
    freeze_partial_layers(model, freeze_keywords)

    optimizer = build_optimizer(model, config)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=1000 * config['end_epoch'],
        eta_min=config.get('eta_min', 1e-6)
    )

    net_grad = Get_gradient_nopadding_d()
    net_grad.cuda()

    # ====== 微调关键：加载预训练权重 ======
    load_pretrained_weights(
        model=model,
        pretrained_file=config.get('pretrained_file', ''),
        strict=config.get('strict_load', False)
    )

    start_epoch = 0
    iteration = 0
    total_iteration = 1000 * config['end_epoch']

    best_psnr = -1e8
    best_ssim = -1e8

    prev_time = time.time()

    while iteration < total_iteration:
        model.train()
        losses = AverageMeter()
        losses_l1 = AverageMeter()
        losses_ssim = AverageMeter()
        losses_perceptual = AverageMeter()
        losses_texture = AverageMeter()

        for lr, rgb, hr, clip_feature in train_loader:
            if iteration >= total_iteration:
                break

            lr = lr.cuda(non_blocking=True)
            rgb = rgb.cuda(non_blocking=True)
            hr = hr.cuda(non_blocking=True)
            clip_feature = clip_feature.cuda(non_blocking=True)

            optimizer.zero_grad()

            ms_output, output = model(rgb, lr)

            l1_loss = criterion_L1(output, hr)
            ssim_loss = 1 - criterion_SSIM(output, hr)
            perceptual_loss = criterion_Perceptual(output, hr)
            texture_loss = criterion_texture(output, hr)

            loss = 7 * l1_loss + ssim_loss + 0.15 * perceptual_loss + 0.2 * texture_loss

            loss.backward()
            optimizer.step()
            scheduler.step()

            losses.update(loss.data)
            losses_l1.update(l1_loss.data)
            losses_ssim.update(ssim_loss.data)
            losses_perceptual.update(perceptual_loss.data)
            losses_texture.update(texture_loss.data)

            iteration += 1

            iters_done = iteration
            iters_left = total_iteration - iters_done
            time_left = datetime.timedelta(seconds=iters_left * (time.time() - prev_time))
            prev_time = time.time()

            if iteration % config.get('print_freq', 100) == 0:
                print(
                    f'[Iter: {iteration}/{total_iteration}], '
                    f'LR={optimizer.param_groups[0]["lr"]:.9f}, '
                    f'Train Loss={losses.avg:.9f}, '
                    f'L1 Loss={losses_l1.avg:.9f}, '
                    f'SSIM Loss={losses_ssim.avg:.9f}, '
                    f'Perceptual Loss={losses_perceptual.avg:.9f}, '
                    f'Texture Loss={losses_texture.avg:.9f}, '
                    f'Time left: {time_left}'
                )

            val_freq = config.get('val_freq', 1000 * max(1, (4 // config['batch_size'])))
            if iteration % val_freq == 0:
                psnr, ssim = validate(model, val_loader, criterion_PSNR, criterion_SSIM)
                current_epoch = iteration // 1000

                print(f'[Epoch: {current_epoch}/{config["end_epoch"]}], PSNR={psnr:.4f}, SSIM={ssim:.4f}')

                if config.get('use_swanlab', False):
                    swanlab.log({
                        'Train Loss': losses.avg.item(),
                        'L1 Loss': losses_l1.avg.item(),
                        'SSIM Loss': losses_ssim.avg.item(),
                        'Perceptual Loss': losses_perceptual.avg.item(),
                        'Texture Loss': losses_texture.avg.item(),
                        'PSNR': psnr,
                        'SSIM': ssim,
                        'Learning Rate': optimizer.param_groups[0]['lr'],
                    })

                writer.add_scalar('Train Loss', losses.avg, current_epoch)
                writer.add_scalar('L1 Loss', losses_l1.avg, current_epoch)
                writer.add_scalar('SSIM Loss', losses_ssim.avg, current_epoch)
                writer.add_scalar('Perceptual Loss', losses_perceptual.avg, current_epoch)
                writer.add_scalar('Texture Loss', losses_texture.avg, current_epoch)
                writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], current_epoch)
                writer.add_scalar('PSNR', psnr, current_epoch)
                writer.add_scalar('SSIM', ssim, current_epoch)

                # 保存普通 checkpoint
                save_checkpoint(config['outf'], current_epoch, iteration, model, optimizer)

                # ====== 保存 best PSNR ======
                if psnr > best_psnr:
                    best_psnr = psnr
                    best_psnr_path = os.path.join(config['outf'], 'best_psnr.pth')
                    torch.save(get_model_state_dict(model), best_psnr_path)
                    print(
                        f"✅ Best PSNR model saved to: {best_psnr_path} | "
                        f"PSNR={best_psnr:.4f}, SSIM={ssim:.4f}"
                    )

                # ====== 保存 best SSIM ======
                if ssim > best_ssim:
                    best_ssim = ssim
                    best_ssim_path = os.path.join(config['outf'], 'best_ssim.pth')
                    torch.save(get_model_state_dict(model), best_ssim_path)
                    print(
                        f"✅ Best SSIM model saved to: {best_ssim_path} | "
                        f"PSNR={psnr:.4f}, SSIM={best_ssim:.4f}"
                    )

    # 保存最终模型
    final_model_path = os.path.join(config['outf'], config.get('final_model_name', 'finetune_final.pth'))
    torch.save(get_model_state_dict(model), final_model_path)
    print(f"✅ Final model saved to: {final_model_path}")

    writer.close()
    print("Finetuning complete.")


if __name__ == '__main__':
    main()
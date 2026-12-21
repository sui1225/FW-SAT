import os
import shutil
import torch
from torch.utils.data import DataLoader
from utils import Loss_PSNR, AverageMeter
from pytorch_ssim import SSIM
import yaml
from torchvision.transforms import ToPILImage
from dataloader1 import TestDataset
import torch.nn.functional as F

def load_config(config_path='config_test.yaml'):
    with open(config_path, 'r') as config_file:
        return yaml.safe_load(config_file)
def setup_environment(config):
    os.environ['CUDA_DEVICE_ORDER'] ='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] =config['gpu_ids']
    os.makedirs(config['outf'], exist_ok=True)
    shutil.copy2('config_test.yaml', config['outf'])
def test_bicubic(test_loader, device, save_dir='./results_bicubic'):
    os.makedirs(save_dir, exist_ok=True)

    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    psnr_loss = Loss_PSNR().to(device)
    ssim_loss = SSIM().to(device)
    to_pil = ToPILImage()

    with torch.no_grad():
        for idx, (lr, rgb, hr) in enumerate(test_loader):
            lr, rgb, hr = lr.to(device), rgb.to(device), hr.to(device)

            # Bicubic 上采样到 HR 尺寸 )
            output = F.interpolate(lr, size=(hr.shape[-2],hr.shape[-1]), mode='bicubic', align_corners=False)

            # 如果尺寸有微小不一致，再裁一下
            h = min(output.shape[-2], hr.shape[-2])
            w = min(output.shape[-1], hr.shape[-1])
            output = output[:, :, :h, :w]
            hr = hr[:, :, :h, :w]

            psnr = psnr_loss(output, hr).item()
            ssim = ssim_loss(output, hr).item()

            psnr_meter.update(psnr)
            ssim_meter.update(ssim)

            print(f'Bicubic | PSNR: {psnr:.4f}, SSIM: {ssim:.4f}')

            output_img = to_pil(output.squeeze().clamp(0, 1).cpu())
            #lr_img = to_pil(lr.squeeze().repeat(3, 1, 1).clamp(0, 1).cpu())
            #rgb_img = to_pil(rgb.squeeze().clamp(0, 1).cpu())
            #hr_img = to_pil(hr.squeeze().clamp(0, 1).cpu())

            output_img.save(os.path.join(save_dir, f'bicubic_{idx:03d}.png'))
            #lr_img.save(os.path.join(save_dir, f'lr_{idx:03d}.png'))
            #rgb_img.save(os.path.join(save_dir, f'rgb_{idx:03d}.png'))
            #hr_img.save(os.path.join(save_dir, f'gt_{idx:03d}.png'))

    print(f"\n✅ Bicubic Avg PSNR: {psnr_meter.avg:.4f}, Avg SSIM: {ssim_meter.avg:.4f}")
    
def main():
    config = load_config()
    setup_environment(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("🔧 Loading test dataset...")
    test_dataset = TestDataset(upscale=config['upscale_factor'])
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    print("🚀 Running Bicubic baseline on test set...")
    test_bicubic(test_loader, device)

if __name__ == '__main__':
    main()

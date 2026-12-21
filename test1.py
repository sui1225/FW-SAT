import os
import shutil
import torch
from torch.utils.data import DataLoader
from network_swinir import SwinIR
from utils import Loss_PSNR, AverageMeter
from pytorch_ssim import SSIM
import yaml
from torchvision.transforms import ToPILImage
from dataloader1 import TestDataset
import torch.nn.functional as F

# 加载配置
def load_config(config_path='config_test.yaml'):
    with open(config_path, 'r') as config_file:
        return yaml.safe_load(config_file)
def setup_environment(config):
    os.environ['CUDA_DEVICE_ORDER'] ='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] =config['gpu_ids']
    os.makedirs(config['outf'], exist_ok=True)
    shutil.copy2('config_test.yaml', config['outf'])
# 初始化模型
#def load_model(model_path, device):
    #model = FW_SAT().to(device)
    
    #model.load_state_dict(torch.load(model_path))
    #model.eval()
    #return model
def load_model(model_path, device):
    #scale = 8
    #model = AHMF(scale=8).cuda()
    model=SwinIR(upscale=8, img_size=64,
                   window_size=8, img_range=1., depths=(6, 6, 6, 6,6,6),
                   embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2, upsampler='pixelshuffle').cuda()
    #model = SGNet(num_feats=16, kernel_size=3, scale=4).cuda()
    #model = DAGF().cuda()
    


    checkpoint = torch.load(model_path, map_location=device)

    # 判断 checkpoint 结构
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint  # 兼容直接保存state_dict的情况

    # 处理DDP导致的 'module.' 前缀问题
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[7:]  # 去掉'module.'
        new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    print("✅ Model loaded successfully.")
    return model

# 测试函数
def test_model(model, test_loader, device,save_dir='./results1'):
    os.makedirs(save_dir, exist_ok=True)

    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()

    psnr_loss = Loss_PSNR().to(device)
    ssim_loss = SSIM().to(device)
    to_pil=ToPILImage()

    with torch.no_grad():
        for idx,(lr, rgb, hr) in enumerate(test_loader):
            lr, rgb, hr = lr.to(device), rgb.to(device), hr.to(device)
            output = model(lr)


            psnr = psnr_loss(output, hr).item()
            ssim = ssim_loss(output, hr).item()

            psnr_meter.update(psnr)
            ssim_meter.update(ssim)

            print( f'PSNR: {psnr:.4f}, SSIM: {ssim:.4f}')
            output_img = to_pil(output.squeeze().clamp(0, 1).cpu())
            #lr_img = to_pil(lr.squeeze().repeat(3, 1, 1).clamp(0, 1).cpu())  # 若 LR 是单通道
            #rgb_img = to_pil(rgb.squeeze().clamp(0, 1).cpu())
            #hr_img = to_pil(hr.squeeze().clamp(0, 1).cpu())

            output_img.save(os.path.join(save_dir,f'output_{idx:03d}.png'))
            #lr_img.save(os.path.join(save_dir, f"lr_{idx:03d}.png"))
            #rgb_img.save(os.path.join(save_dir, f"rgb_{idx:03d}.png"))
            #hr_img.save(os.path.join(save_dir, f"gt_{idx:03d}.png"))


    print(f"\n✅ Avg PSNR: {psnr_meter.avg:.4f}, Avg SSIM: {ssim_meter.avg:.4f}")

# 主函数
def main():
    config = load_config()
    setup_environment(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("🔧 Loading test dataset...")
    test_dataset = TestDataset(upscale=config['upscale_factor'])  # 你需要实现这个类
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    model_path = os.path.join(config['outf'], 'swinirx4_m3fd.pth')
    print(f"📦 Loading model from: {model_path}")
    model = load_model(model_path, device)

    print("🚀 Running inference on test set...")
    test_model(model, test_loader, device)

if __name__ == '__main__':
    main()

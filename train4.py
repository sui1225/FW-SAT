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
torch.cuda.set_device(1)
from sfitnet import Net1
import swanlab
from common1 import *




def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Load configuration
def load_config(config_path='option.yaml'):
    with open(config_path, 'r') as config_file:
        return yaml.safe_load(config_file)


def setup_environment(config):
    os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
    os.environ["CUDA_VISIBLE_DEVICES"] = config['gpu_id']
    os.makedirs(config['outf'], exist_ok=True)
    shutil.copy2('option.yaml', config['outf'])


def initialize_tensorboard(outf):
    return SummaryWriter(outf)


def load_datasets(config):
    CLIP_DIR = 'prior1/clip_features/'
    train_data = RandomTrainDataset(crop_size=config['patch_size'], upscale=config['upscale_factor'],
                                    clip_features_dir=CLIP_DIR)
    val_data = ValidDataset(upscale=config['upscale_factor'])
    train_loader = DataLoader(dataset=train_data, batch_size=config['batch_size'], shuffle=True, num_workers=0,
                              pin_memory=True)
    val_loader = DataLoader(dataset=val_data, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader


def initialize_model():
    model=Net1(num_channels=4,base_filter=64).cuda()
    
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    return model


def load_checkpoint(model, optimizer, resume_file):
    if os.path.isfile(resume_file):
        print(f"=> Loading checkpoint '{resume_file}'")
        checkpoint = torch.load(resume_file)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        return checkpoint['epoch'], checkpoint['iter']
    return 0, 0


def validate(model, val_loader, criterion_PSNR, criterion_SSIM):
    model.eval()
    losses_psnr = AverageMeter()
    losses_ssim = AverageMeter()

    for lr, rgb, hr, clip_feature in val_loader:
        lr, rgb, hr, clip_feature = lr.cuda(), rgb.cuda(), hr.cuda(), clip_feature.cuda()
        with torch.no_grad():
            output = model(lr,rgb)
            # output = model(rgb, lr)

            loss_psnr = criterion_PSNR(output, hr)
            loss_ssim = criterion_SSIM(output, hr)
            losses_psnr.update(loss_psnr.data)
            losses_ssim.update(loss_ssim.data)
    return losses_psnr.avg, losses_ssim.avg

class newLoss(nn.Module):
    def __init__(self,r1=1.1,r2=1000,offset=0.9995):
        super(newLoss, self).__init__()
        self.r1=r1
        self.r2=r2
        self.offset=offset
        print("new loss maked")
    def forward(self, input,target):
        del_x=torch.abs(input-target)
        compare_mut=torch.ones_like(del_x)
        y = ((del_x*255)**self.r1/255)*del_x*1#((torch.minimum(self.offset+del_x,compare_mut))**self.r2)
        return torch.sum(y)
    
def main():
    config = load_config()
    setup_environment(config)
    set_random_seed(config['seed'])
    writer = initialize_tensorboard(config['outf'])
    #swanlab.login(api_key="b4xwxClvNtSaeZjzLWnBW")
    #swanlab.init(project="achieve", config=config)

    print("\nLoading dataset...")
    train_loader, val_loader = load_datasets(config)
    criterion_L1 = nn.L1Loss().cuda()
    criterion_PSNR = Loss_PSNR().cuda()
    criterion_SSIM = SSIM().cuda()
    criterion_Perceptual = VGGPerceptualLoss().cuda()
    criterion_texture = HighFrequencyLoss().cuda()
    criterion_fre = newLoss().cuda()
 
    

    model = initialize_model()
    optimizer = optim.Adam(model.parameters(), lr=float(config['init_lr']), betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000 * config['end_epoch'], eta_min=1e-6)
    net_grad = Get_gradient_nopadding_d()
    net_grad.cuda()

    start_epoch, iteration = load_checkpoint(model, optimizer, config['resume_file'])
    total_iteration = 1000 * config['end_epoch']
    best_psnr, best_ssim = 0, 0
    prev_time = time.time()

    while iteration < total_iteration:
        model.train()
        losses = AverageMeter()
        losses_l1 = AverageMeter()
        losses_ssim = AverageMeter()
        losses_perceptual = AverageMeter()
        loss_fre = AverageMeter()
        # losses_grad = AverageMeter()

        for lr, rgb, hr, clip_feature in train_loader:
            lr, rgb, hr, clip_feature = lr.cuda(), rgb.cuda(), hr.cuda(), clip_feature.cuda()
            optimizer.zero_grad()
            # ms_output,output,contrast_loss = model(rgb, lr,clip_feature)
            output = model(lr,rgb)
            
            # output = model(rgb, lr)

            l1_loss = criterion_L1(output, hr)
            fre = criterion_fre(output,hr)
            #ssim_loss = 1 - criterion_SSIM(output, hr)
            #perceptual_loss = criterion_Perceptual(output, hr)
            #texture_loss = criterion_texture(output, hr)
            loss = l1_loss 

            loss.backward()
            optimizer.step()
            scheduler.step()

            losses.update(loss.data)
            losses_l1.update(l1_loss.data)
            iteration += 1
            iters_done = iteration
            iters_left = total_iteration - iters_done
            time_left = datetime.timedelta(seconds=iters_left * (time.time() - prev_time))
            prev_time = time.time()

            if iteration % 100 == 0:
                print(f'[Iter: {iteration}/{total_iteration}], LR={optimizer.param_groups[0]["lr"]:.9f}, '
                      f'Train Loss={losses.avg:.9f}, L1 Loss={losses_l1.avg:.9f}, '
                      f'Time left: {time_left}')  # ,Grad Loss={losses_grad.avg:.9f}

            if iteration % (1000 * (4 // config['batch_size'])) == 0:
                psnr, ssim = validate(model, val_loader, criterion_PSNR, criterion_SSIM)
                print(f'[Epoch: {iteration // 1000}/{config["end_epoch"]}], PSNR={psnr:.4f}, SSIM={ssim:.4f}')
                #swanlab.log({  # ✅ SwanLab 日志记录
                    #'Train Loss': losses.avg.item(),
                    #'L1 Loss': losses_l1.avg.item(),
                    #'SSIM Loss': losses_ssim.avg.item(),
                    #'PSNR': psnr,
                    #'SSIM': ssim,
                #})
                writer.add_scalar('Train Loss', losses.avg, iteration // 1000)
                writer.add_scalar('L1 Loss', losses_l1.avg, iteration // 1000)
                writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], iteration // 1000)
                writer.add_scalar('PSNR', psnr, iteration // 1000)
                writer.add_scalar('SSIM', ssim, iteration // 1000)

                if (psnr > best_psnr or ssim > best_ssim) and iteration // 1000 > 90:
                    best_psnr = max(psnr, best_psnr)
                    best_ssim = max(ssim, best_ssim)
                    save_checkpoint(config['outf'], iteration // 1000, iteration, model, optimizer)

    FW_SAT_model = os.path.join(config['outf'], 'sfitnetx4.pth')
    torch.save(model.state_dict(), FW_SAT_model)
    print(f"✅ Final model saved to: {FW_SAT_model}")

    print("Training complete.")
 

if __name__ == '__main__':
    main()

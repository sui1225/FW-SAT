import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2


# ---------------------------------------------
# 1. Sobel 梯度提取模块（单通道）
# ---------------------------------------------
class Get_gradient_sobel(nn.Module):
    def __init__(self):
        super(Get_gradient_sobel, self).__init__()
        kernel_v = [[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]]
        kernel_h = [[-1,  0,  1],
                    [-2,  0,  2],
                    [-1,  0,  1]]

        kernel_h = torch.FloatTensor(kernel_h).unsqueeze(0).unsqueeze(0)
        kernel_v = torch.FloatTensor(kernel_v).unsqueeze(0).unsqueeze(0)

        self.weight_h = nn.Parameter(kernel_h, requires_grad=False)
        self.weight_v = nn.Parameter(kernel_v, requires_grad=False)

    def forward(self, x):
        # x: [B, 1, H, W]
        x_v = F.conv2d(x, self.weight_v, padding=1)
        x_h = F.conv2d(x, self.weight_h, padding=1)
        x = torch.sqrt(x_v * x_v + x_h * x_h + 1e-6)
        return x  # [B, 1, H, W]


# ---------------------------------------------
# 2. 加载灰度图像
# ---------------------------------------------
def load_gray(path):
    img = Image.open(path).convert("L")
    img = np.array(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
    return img


# ---------------------------------------------
# 3. 百分位归一化
# ---------------------------------------------
def normalize_percentile(x, low=1, high=99):
    lo = np.percentile(x, low)
    hi = np.percentile(x, high)
    x = np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)
    return x


# ---------------------------------------------
# 4. 可视化 Sobel 梯度图
# ---------------------------------------------
def visualize_gradient(grad_tensor, save_path=None, gamma=0.5, smooth=True):
    g = grad_tensor[0, 0].detach().cpu().numpy()

    # 百分位归一化，避免极强边缘压制弱边缘
    g_norm = normalize_percentile(g, low=1, high=99)

    # 轻微平滑，让边缘更连续
    if smooth:
        g_norm = cv2.GaussianBlur(g_norm, (3, 3), 0)

    # gamma增强，让弱边缘更明显
    g_enhanced = np.power(g_norm, gamma)

    plt.figure(figsize=(6, 6))
    plt.imshow(g_enhanced, cmap='gray')
    plt.axis('off')
    plt.tight_layout()

    if save_path is not None:
        g_img = (g_enhanced * 255).astype(np.uint8)
        Image.fromarray(g_img).save(save_path)

    plt.show()


# ---------------------------------------------
# 5. 主流程
# ---------------------------------------------
if __name__ == "__main__":
    image_path = "data/data1/infrared/test/GT/037_02_D1_th.bmp"#"data/data1/infrared/test/LR_x8/037_02_D1_th.bmp"#"data/data1/visible/test/037_02_D1_vis.bmp"#

    # 加载灰度红外图
    img = load_gray(image_path)

    # 先上采样到原尺度，便于观察梯度
    img = F.interpolate(img, scale_factor=8, mode='bicubic', align_corners=False)

    # Sobel 梯度提取
    grad_model = Get_gradient_sobel()
    grad_map = grad_model(img)

    # 可视化并保存
    visualize_gradient(
        grad_map,
        save_path="grad_sobel_single_channel_gt.png",
        gamma=0.45,
        smooth=True
    )

    print("Sobel 梯度图已保存为 grad_sobel_single_channel.png")
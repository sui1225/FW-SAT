import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import torch.nn as nn
import clip
from clip. model import ModifiedResNet
import os

class CLIP_Semantic_extractor(nn.Module):
    def __init__(self, model_name='ViT-B/16', layer_idx=9,device='cpu'):
        super().__init__()
        assert isinstance(layer_idx, int) and layer_idx >= 0, "layer_idx must be int >=0"
        self.layer_idx = layer_idx
        model, _ = clip.load(model_name, device=device)
        visual = model.visual.float()  # VisionTransformer

        self.visual = visual
     
        self.register_buffer('mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1,3,1,1))
        self.register_buffer('std',  torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1,3,1,1))

        # freeze params
        for p in self.visual.parameters():
            p.requires_grad = False

    def forward(self, x):
        B = x.shape[0]
   
        x_resized = F.interpolate(x, size=(224,224), mode='bicubic', align_corners=False)

        x_norm = (x_resized- self.mean) / self.std
        x_norm = x_norm.type(self.visual.conv1.weight.dtype)

        x = self.visual.conv1(x_norm)  # [B, dim, H', W']
        x = x.reshape(B, self.visual.conv1.out_channels, -1)  # [B, dim, num_patches]
        x = x.permute(0, 2, 1)  # [B, num_patches, dim]

        cls_token = self.visual.class_embedding.to(x.device).unsqueeze(0).expand(B, -1, -1)  # [B,1,dim]
        x = torch.cat([cls_token, x], dim=1)  # [B, 1+N, dim]

        x = x + self.visual.positional_embedding.to(x.device)

        if hasattr(self.visual, "ln_pre"):
            x = self.visual.ln_pre(x)

        blocks = list(self.visual.transformer.resblocks)
        max_idx = min(self.layer_idx, len(blocks)-1)
        for i in range(0, max_idx + 1):
            x = blocks[i](x)

        if hasattr(self.visual, "ln_post"):
            x = self.visual.ln_post(x)

        patch_tokens = x[:, 1:, :].contiguous()  # [B, N, dim]
        return patch_tokens
# ==========================================
# 2. 热力图生成与叠加逻辑
# ==========================================
def visualize_and_save(img_path, patch_tokens, output_dir="vis_results", grid_size=(14, 14)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    file_name = os.path.basename(img_path).split('.')[0]
    
    # 1. 转换原始图像用于叠加显示
    orig_img = Image.open(img_path).convert('RGB')
    orig_img = orig_img.resize((224, 224))
    img_array = np.array(orig_img)

    # 2. 计算特征的激活强度 (L2 Norm)
    # [1, 196, 768] -> [196]
    activations = torch.norm(patch_tokens[0], p=2, dim=-1)
    
    # 3. 重塑并归一化热力图
    h, w = grid_size
    heatmap = activations.reshape(h, w).detach().cpu().numpy()
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    # 4. 使用高质量插值放大到原图尺寸
    heatmap_resized = cv2.resize(heatmap, (224, 224), interpolation=cv2.INTER_CUBIC)
    
    # 5. 应用颜色映射 (Jet: 蓝->红)
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # 6. 生成叠加图
    overlay = cv2.addWeighted(img_array, 0.6, heatmap_color_rgb, 0.4, 0)

    # --- 绘图与保存 ---
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img_array)
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap_resized, cmap='jet')
    plt.title(f"Layer {extractor.layer_idx} Activation")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Semantic Overlay")
    plt.axis('off')

    # 保存对比结果图 (Matplotlib)
    save_path_comp = os.path.join(output_dir, f"{file_name}_layer{extractor.layer_idx}_comp.png")
    plt.savefig(save_path_comp, bbox_inches='tight', dpi=300)
    
    # 保存单独的高清叠加图 (OpenCV)
    save_path_overlay = os.path.join(output_dir, f"{file_name}_overlay.jpg")
    cv2.imwrite(save_path_overlay, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    print(f"Success: Results saved to {output_dir}")
    plt.show()

# ==========================================
# 3. 主程序入口
# ==========================================
if __name__ == "__main__":
    # 配置环境
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 初始化提取器 (ViT-B/16, 第 9 层)
    extractor = CLIP_Semantic_extractor(layer_idx=9, device=device).to(device).eval()

    # 图片路径 (确保该路径下有图片)
    test_image = "data/data1/visible/train/050_01_D2_vis.bmp" 
    
    if os.path.exists(test_image):
        # 读取图片并转为 Tensor [1, 3, H, W]
        img_pil = Image.open(test_image).convert('RGB')
        img_tensor = torch.from_numpy(np.array(img_pil)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        img_tensor = img_tensor.to(device)

        # 提取语义特征
        with torch.no_grad():
            features = extractor(img_tensor)
            print(f"Feature shape: {features.shape}") # 预期 [1, 196, 768]

        # 执行可视化并保存
        visualize_and_save(test_image, features)
    else:
        print(f"Error: Cannot find image '{test_image}'. Please check the path.")
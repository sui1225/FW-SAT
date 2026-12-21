import torch
import clip
from PIL import Image
import matplotlib.pyplot as plt

device = "cpu"
model, preprocess = clip.load("ViT-B/16", device=device)
model.eval()

# 读取图像
image = preprocess(Image.open("data/data1/visible/train/007_01_D3_vis.bmp")).unsqueeze(0).to(device)

attn_maps = []

def save_attn_map(module, input, output):
    # output 是 tuple: (attn_output, attn_weights 或 None)
    if isinstance(output, tuple):
        attn_output, attn_weight = output
        if attn_weight is not None:
            attn_maps.append(attn_weight.detach().cpu())
    else:
        # 有些模型返回的就是 attention weights
        attn_maps.append(output.detach().cpu())

# 给所有 attention block 注册 hook
for blk in model.visual.transformer.resblocks:
    blk.attn.register_forward_hook(save_attn_map)

# 前向一次
with torch.no_grad():
    _ = model.encode_image(image)

print("捕获到注意力数量:", len(attn_maps))
print("注意力 shape:", attn_maps[0].shape)

# 可视化第一层注意力
attn = attn_maps[-1][0].mean(0)    # [197,197]
plt.imshow(attn)
plt.colorbar()
plt.show()

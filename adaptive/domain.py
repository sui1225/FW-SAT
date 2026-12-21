import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse


class DualDomainFusionModule(nn.Module):
    
    def __init__(self, in_channels=32, base_channels=64, wave='haar'):
        super().__init__()
        
        self.dwt = DWTForward(J=1, wave=wave, mode='zero')
        self.iwt = DWTInverse(wave=wave, mode='zero')
        
        self.freq_conv_ll_h = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, 1, 1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.freq_conv_hf_h = nn.Sequential(
            nn.Conv2d(in_channels * 3, base_channels, 3, 1, 1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.freq_conv_hf_m = nn.Sequential(
            nn.Conv2d(in_channels * 3, base_channels, 3, 1, 1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.freq_gap = nn.AdaptiveAvgPool2d(1)
        self.freq_channel_attn = nn.Sequential(
            nn.Conv2d(base_channels * 3, base_channels, 1),  # 3个分支拼接后
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels * 3, 1),
            nn.Sigmoid()
        )
        
        self.freq_conv_chain = nn.Sequential(
            nn.Conv2d(base_channels * 3, base_channels * 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, 1, 1)
        )
        
        self.freq_to_ll = nn.Conv2d(base_channels, in_channels, 1)
        self.freq_to_hf = nn.Conv2d(base_channels, in_channels * 3, 1)
        
        self.spatial_gap = nn.AdaptiveAvgPool2d(1)
        self.spatial_conv1x1_h = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 1),
            nn.ReLU(inplace=True)
        )
        self.spatial_conv1x1_m = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 1),
            nn.ReLU(inplace=True)
        )
        
        self.spatial_mlp = nn.Sequential(
            nn.Linear(base_channels, base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Linear(base_channels * 2, base_channels),
            nn.ReLU(inplace=True)
        )
        
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 1)
        )
        
        self.spatial_out_conv = nn.Sequential(
            nn.Conv2d(base_channels, in_channels, 1),
            nn.ReLU(inplace=True)
        )
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, base_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, in_channels, 1)
        )
        
        self.res_weight = nn.Parameter(torch.ones(1))
        
    def frequency_branch(self, h_in, m_in):
        
        B, C, H, W = h_in.shape
        
        LL_h, HF_h = self.dwt(h_in)
        
        HF_h_cat = HF_h[0].view(B, C*3, H//2, W//2)
        
        LL_m, HF_m = self.dwt(m_in)
        HF_m_cat = HF_m[0].view(B, C*3, H//2, W//2)
        
        ll_feat = self.freq_conv_ll_h(LL_h)  # (B, base_ch, H/2, W/2)
        
        hf_h_feat = self.freq_conv_hf_h(HF_h_cat)  # (B, base_ch, H/2, W/2)
        
        hf_m_feat = self.freq_conv_hf_m(HF_m_cat)  # (B, base_ch, H/2, W/2)
        
        freq_concat = torch.cat([ll_feat, hf_h_feat, hf_m_feat], dim=1)  
        
        gap_feat = self.freq_gap(freq_concat)  # (B, 3*base_ch, 1, 1)
        channel_weight = self.freq_channel_attn(gap_feat)  # (B, 3*base_ch, 1, 1)
        freq_weighted = freq_concat * channel_weight
        
        freq_processed = self.freq_conv_chain(freq_weighted)  # (B, base_ch, H/2, W/2)
        
        LL_recon = self.freq_to_ll(freq_processed)  # (B, C, H/2, W/2)
        HF_recon = self.freq_to_hf(freq_processed)  # (B, 3C, H/2, W/2)
        
        HF_recon = HF_recon.view(B, C, 3, H//2, W//2)
        
        h_freq_reconstructed = self.iwt((LL_recon, [HF_recon]))  # (B, C, H, W)
        
        return h_freq_reconstructed
    
    def spatial_branch(self, h_in, m_in):
        
        B, C, H, W = m_in.shape
        
        gap_h = self.spatial_gap(h_in)  # (B, C, 1, 1)
        
        conv_h = self.spatial_conv1x1_h(gap_h)  # (B, base_ch, 1, 1)
        
        flat_h = conv_h.view(B, -1)  # (B, base_ch)
        mlp_h = self.spatial_mlp(flat_h)  # (B, base_ch)
        
        gap_m = self.spatial_gap(m_in)  # (B, C, 1, 1)
        
        conv_m = self.spatial_conv1x1_m(gap_m)  # (B, base_ch, 1, 1)
        
        flat_m = conv_m.view(B, -1)  # (B, base_ch)
        mlp_m = self.spatial_mlp(flat_m)  # (B, base_ch)
        
        mlp_fused = mlp_h + mlp_m  # (B, base_ch)
        mlp_fused = mlp_fused.view(B, -1, 1, 1)  # (B, base_ch, 1, 1)
        
        spatial_feat = self.spatial_conv(m_in)  # (B, base_ch, H, W)
        
        spatial_weighted = spatial_feat * mlp_fused  # (B, base_ch, H, W)
        
        m_spatial_out = self.spatial_out_conv(spatial_weighted)  # (B, C, H, W)
        
        return m_spatial_out
    
    def forward(self, h_in, m_in):
        
        h_freq = self.frequency_branch(h_in, m_in)
        
        m_spatial = self.spatial_branch(h_in, m_in)
        
        dual_concat = torch.cat([h_freq, m_spatial], dim=1)
        fused = self.fusion_conv(dual_concat)
        
        h_out = h_in + self.res_weight * fused
        m_out = m_in + m_spatial
        
        return h_out, m_out


# ============ 测试代码 ============
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建模型
    model = DualDomainFusionModule(
        in_channels=32,
        base_channels=64,
        wave='haar'
    ).to(device)
    
    # 创建测试数据
    batch_size = 2
    h_in = torch.randn(batch_size, 32, 128, 128).to(device)  # 高层特征
    m_in = torch.randn(batch_size, 32, 128, 128).to(device)  # 中层特征
    
    # 前向传播
    with torch.no_grad():
        h_out, m_out = model(h_in, m_in)
    
    print("="*50)
    print("双域融合模块测试")
    print("="*50)
    print(f"输入 H_in shape: {h_in.shape}")
    print(f"输入 M_in shape: {m_in.shape}")
    print(f"输出 H_out shape: {h_out.shape}")
    print(f"输出 M_out shape: {m_out.shape}")
    print("="*50)
    
    # 参数统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print("="*50)
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
import math

class ChannelWeights(nn.Module):
    def __init__(self, dim, reduction=1):
        super(ChannelWeights, self).__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
                    nn.Linear(self.dim * 4, self.dim * 4 // reduction),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.dim * 4 // reduction, self.dim * 2), 
                    nn.Sigmoid())

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x = torch.cat((x1, x2), dim=1)
        avg = self.avg_pool(x).view(B, self.dim * 2)
        max = self.max_pool(x).view(B, self.dim * 2)
        y = torch.cat((avg, max), dim=1) # B 4C
        y = self.mlp(y).view(B, self.dim * 2, 1)
        channel_weights = y.reshape(B, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4) # 2 B C 1 1
        return channel_weights


class SpatialWeights(nn.Module):
    def __init__(self, dim, reduction=1):
        super(SpatialWeights, self).__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
                    nn.Conv2d(self.dim * 2, self.dim // reduction, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(self.dim // reduction, 2, kernel_size=1), 
                    nn.Sigmoid())

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x = torch.cat((x1, x2), dim=1) # B 2C H W
        spatial_weights = self.mlp(x).reshape(B, 2, 1, H, W).permute(1, 0, 2, 3, 4) # 2 B 1 H W
        return spatial_weights


class FeatureRectifyModule(nn.Module):
    def __init__(self, dim, reduction=1,):
        super(FeatureRectifyModule, self).__init__()

        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)
        self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)
        self.gate = nn.Sequential(
                    nn.Linear(dim * 2, dim * 2 // reduction),
                    nn.ReLU(inplace=True),
                    nn.Linear(dim * 2 // reduction, dim),
                    nn.Sigmoid())
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
    
    def forward(self, x1, x2):
        B1, C1, H1, W1 = x1.shape
        channel_weights = self.channel_weights(x1, x2)
        spatial_weights = self.spatial_weights(x1, x2)
        x1_flat = x1.flatten(2).transpose(1, 2)  ##B HXW C
        x2_flat = x2.flatten(2).transpose(1, 2)  ##B HXW C
        gated_weight = self.gate(torch.cat((x1_flat, x2_flat), dim=2))  ##B HXW C
        gated_weight = gated_weight.reshape(B1, H1, W1, C1).permute(0, 3, 1, 2).contiguous() # B C H W
        out_x1 = x1 + gated_weight * channel_weights[1] * x2 + gated_weight * spatial_weights[1] * x2
        out_x2 = x2 + (1-gated_weight) * channel_weights[0] * x1 + (1-gated_weight) * spatial_weights[0] * x1
        return out_x1, out_x2 
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class CBR(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class FusionAttentionBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

       
        self.cbr = CBR(channels, channels)
     
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.align_conv = nn.Conv2d(64, channels, kernel_size=1)

        self.conv1d = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=True)

        self.sigmoid = nn.Sigmoid()

    def forward(self, Fi_r, Fe):
        Fe = self.align_conv(Fe)
        F_ie_r = Fi_r * Fe + Fi_r
        F_cbr = self.cbr(F_ie_r)
        w = self.gap(F_cbr)              # [B, C, 1, 1]
        w = w.squeeze(-1).transpose(-1, -2)  # [B, 1, C]
        w = self.conv1d(w)               # [B, 1, C]
        w = self.sigmoid(w)
        w = w.transpose(-1, -2).unsqueeze(-1)  # [B, C, 1, 1]
        F_att = F_cbr * w
        Fi_E = F_att + Fi_r

        return Fi_E

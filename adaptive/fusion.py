import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from basicsr.archs.arch_util import *
import numpy as np


class ConvBlock(nn.Module):
    """1x1 卷积块"""
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.PReLU()
    
    def forward(self, x):
        # x shape: (B, C, H, W)
        x = self.conv(x)
        # LayerNorm 需要转换维度
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        x = self.act(x)
        return x
    
def custom_complex_normalization(input_tensor, dim=-1):
    real_part = input_tensor.real
    imag_part = input_tensor.imag
    norm_real = F.softmax(real_part, dim=dim)
    norm_imag = F.softmax(imag_part, dim=dim)

    normalized_tensor = torch.complex(norm_real, norm_imag)

    return normalized_tensor

class DWConvBlock(nn.Module):
    """5x5 深度可分离卷积块"""
    def __init__(self, channels):
        super(DWConvBlock, self).__init__()
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=5, stride=1, 
                                padding=2, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.PReLU()
    
    def forward(self, x):
        x = self.dwconv(x)
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        x = self.act(x)
        return x


class GMM(nn.Module):
    def __init__(self, c):
        super().__init__()

        self.conv_rgb = N.conv(c, c, kernel_size=1, padding=0, mode='C')
        self.conv_nir = N.conv(c, c, kernel_size=1, padding=0, mode='C')
        self.softmax=nn.Softmax(dim=1)
        self.pool= nn.Sequential(N.conv(c, c, kernel_size=1, padding=0, mode='C'),
            LayerNorm2d(c),
            nn.PReLU(),
            N.conv(c, c, kernel_size=1, padding=0, mode='C'),
            LayerNorm2d(c),
            nn.PReLU())
        self.fc_ab = nn.Sequential(
            N.conv(c,c*2,1,padding=0,bias=False, mode='C'))

    def forward(self, rgb, nir):
        feat_1 = self.conv_rgb(rgb)
        feat_2 = self.conv_nir(nir)
        feat_sum = feat_1 + feat_2
        s = self.pool(feat_sum)
        z = s
        ab = self.fc_ab(z)
        B, C, H, W = ab.shape
        ab=ab.view(B,2, C//2,H,W)
        ab=self.softmax(ab)
        a = ab[:,0,...]
        b = ab[:,1,...]
        feat_1 = a * feat_1
        feat_2 = b * feat_2
        return feat_1, feat_2

class LMM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = N.conv(2*c, c, kernel_size=1, padding=0, mode='C')
        self.pool_5= nn.Sequential(N.conv(c, c, kernel_size=5, padding=2, mode='C', groups=c),
            LayerNorm2d(c),
            nn.PReLU(),
            N.conv(c, c, kernel_size=5, padding=2, mode='C', groups=c),
            LayerNorm2d(c),
            nn.PReLU())
        self.fc_ab = nn.Sequential(
            N.conv(c,c*2,1,padding=0,bias=False, mode='C'))
        self.softmax=nn.Softmax(dim=1)

    def forward(self, rgb, nir):
        feat_cat = torch.cat((rgb, nir), dim=1)
        feat = self.conv(feat_cat)
        s = self.pool_5(feat)
        z = s
        ab = self.fc_ab(z)
        B, C, H, W = ab.shape
        ab=ab.view(B,2, C//2,H,W)
        ab=self.softmax(ab)
        a = ab[:,0,...]
        b = ab[:,1,...]
        feat_1 = a * rgb
        feat_2 = b * nir
        return feat_1, feat_2


class SelectiveFusion(nn.Module):
    """选择性融合模块 (Selective Fusion Module)"""
    def __init__(self, rgb_channels, nir_channels, fusion_channels=None):
        super(SelectiveFusion, self).__init__()
        
        self.gmm = GMM(fusion_channels)
        self.lmm = LMM(fusion_channels)
    
    
    def forward(self, rgb, nir):
        
       
        Gn,Gr = self.gmm(rgb,nir)
      
        Wn,Wr = self.lmm(Gn,Gr)
      
        
        fused = Wn+Wr+rgb
        fused = rearrange(fused,'b c h w ->b (h w) c')
        
        
        return fused
    
class AttenFFT(nn.Module):
    def __init__(self, dim, num_heads=2, bias=False, ):
        super(AttenFFT, self).__init__()
        self.num_heads = num_heads

        self.qkv1conv_1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.qkv1conv_3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.qkv1conv_5 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=True),
            nn.BatchNorm2d(dim),
            nn.ReLU(True),
            nn.Conv2d(dim, dim, 1, bias=True),
            nn.Sigmoid())

        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)


    def forward(self, x):
        b, c, h, w = x.shape
        q_s = self.qkv1conv_5(x)
        k_s = self.qkv1conv_3(x)
        v_s = self.qkv1conv_1(x)

        q_s = torch.fft.fft2(q_s.float())
        k_s = torch.fft.fft2(k_s.float())
        v_s = torch.fft.fft2(v_s.float())

        q_s = rearrange(q_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_s = rearrange(k_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_s = rearrange(v_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q_s = torch.nn.functional.normalize(q_s, dim=-1)
        k_s = torch.nn.functional.normalize(k_s, dim=-1)
        attn_s = (q_s @ k_s.transpose(-2, -1)) * self.temperature
        attn_s = custom_complex_normalization(attn_s, dim=-1)


        outr = torch.abs(torch.fft.ifft2(attn_s @ v_s))
        outr = rearrange(outr, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out_f_lr = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float())))
        outr = self.project_out(torch.cat((outr, out_f_lr), 1))


        return outr


class ASI(nn.Module):
    def __init__(self, dim):
        super(ASI, self).__init__()
        self.dim = dim // 4
        self.conv1 = nn.Conv2d(self.dim, self.dim, kernel_size=3, stride=1, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(self.dim, self.dim, kernel_size=3, stride=1, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(self.dim, self.dim, kernel_size=3, stride=1, padding=3, dilation=3)
        self.conv4 = nn.Conv2d(self.dim, self.dim, kernel_size=3, stride=1, padding=4, dilation=4)

        self.fft1 = AttenFFT(self.dim)
        self.fft2 = AttenFFT(self.dim)
        self.fft3 = AttenFFT(self.dim)
        self.fft4 = AttenFFT(self.dim)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=3,padding=1)


    def forward(self, x):
        x1,x2,x3,x4 = torch.chunk(x,4,dim=1)

        x1 = self.fft1(self.conv1(x1)) + x1
        x2 = self.fft2(self.conv2(x2)) + x2
        x3 = self.fft3(self.conv3(x3)) + x3
        x4 = self.fft4(self.conv4(x4)) + x4

        outs = torch.cat((x1,x2,x3,x4),1) + x

        out = self.project_out(outs)

        return out
    
def conv3x3(in_planes, out_planes, stride=1, has_bias=False):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=has_bias)
def conv3x3_bn_relu(in_planes, out_planes, stride=1):
    return nn.Sequential(
        conv3x3(in_planes, out_planes, stride),
        nn.BatchNorm2d(out_planes),
        nn.ReLU(inplace=True),
    )
class sa_layer(nn.Module):
    def __init__(self, channel, groups=4):
        super(sa_layer, self).__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.cweight = nn.Parameter(torch.zeros(1, channel // (2 * groups), 1, 1))
        self.cbias = nn.Parameter(torch.ones(1, channel // (2 * groups), 1, 1))
        self.sweight = nn.Parameter(torch.zeros(1, channel // (2 * groups), 1, 1))
        self.sbias = nn.Parameter(torch.ones(1, channel // (2 * groups), 1, 1))

        self.sigmoid = nn.Sigmoid()
        self.gn = nn.GroupNorm(channel // (2 * groups), channel // (2 * groups))

    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape

        x = x.reshape(b, groups, -1, h, w)
        x = x.permute(0, 2, 1, 3, 4)

        x = x.reshape(b, -1, h, w)

        return x

    def forward(self, x):
        b, c, h, w = x.shape

        x = x.reshape(b * self.groups, -1, h, w)
        x_0, x_1 = x.chunk(2, dim=1)

        # channel attention
        xn = self.avg_pool(x_0)
        xn = self.cweight * xn + self.cbias
        xn = x_0 * self.sigmoid(xn)

        # spatial attention
        xs = self.gn(x_1)
        xs = self.sweight * xs + self.sbias
        xs = x_1 * self.sigmoid(xs)

        # concatenate along channel axis
        out = torch.cat([xn, xs], dim=1)
        out = out.reshape(b, -1, h, w)

        out = self.channel_shuffle(out, 2)

        return out

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = max_out
        x = self.conv1(x)
        return self.sigmoid(x)
    
class MEF(nn.Module):
    def __init__(self, dim):
        super(MEF, self).__init__()

        self.spatial_attention = SpatialAttention()

        self.feir = ASI(dim)
        self.fevi = ASI(dim)

        self.cov = conv3x3_bn_relu(2 * dim, dim)

    def forward(self, ir, vi):
        mul_fuse = ir * vi
        sa = self.spatial_attention(mul_fuse)
        vi = vi * sa + vi
        ir = ir * sa + ir

        vi = self.fevi(vi) + vi
        ir = self.feir(ir) + ir

        out = self.cov(torch.cat((vi, ir), 1))
        out = rearrange(out,'b c h w -> b (h w) c')

        return ir, vi, out
    
class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=4):
        super(ChannelAttention, self).__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
                    nn.Linear(self.dim * 2, self.dim * 2 // reduction),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.dim * 2 // reduction, self.dim * 2))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x = torch.cat((x1, x2), dim=1)
        avg_v = self.avg_pool(x).view(B, self.dim * 2) #B  2C
        max_v = self.max_pool(x).view(B, self.dim * 2)
        
        avg_se = self.mlp(avg_v).view(B, self.dim * 2, 1)
        max_se = self.mlp(max_v).view(B, self.dim * 2, 1)
        
        Stat_out = self.sigmoid(avg_se+max_se).view(B, self.dim * 2, 1)
        channel_weights = Stat_out.reshape(B, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4) # 2 B C 1 1
        return channel_weights



class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=1, reduction=4):
        super(SpatialAttention, self).__init__()
        self.mlp = nn.Sequential(
                    nn.Conv2d(4, 4*reduction, kernel_size),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(4*reduction, 2, kernel_size), 
                    nn.Sigmoid())
    def forward(self, x1, x2):
        B, _, H, W = x1.shape
        x1_mean_out = torch.mean(x1, dim=1, keepdim=True) #B  1  H  W
        x1_max_out, _ = torch.max(x1, dim=1, keepdim=True)  #B  1  H  W
        x2_mean_out = torch.mean(x2, dim=1, keepdim=True) #B  1  H  W
        x2_max_out, _ = torch.max(x2, dim=1, keepdim=True)  #B  1  H  W                
        x_cat = torch.cat((x1_mean_out, x1_max_out,x2_mean_out,x2_max_out), dim=1) # B 4 H W
        spatial_weights = self.mlp(x_cat).reshape(B, 2, 1, H, W).permute(1, 0, 2, 3, 4) # 2 B 1 H W
        return spatial_weights


class MixAttention(nn.Module):
    def __init__(self, dim, reduction=1):
        super(MixAttention, self).__init__()
        self.dim = dim
        self.ca_gate = ChannelAttention(self.dim) 
        self.sa_gate = SpatialAttention(reduction=4)

    def forward(self, x1,x2):
        ca_out = self.ca_gate(x1,x2) # 2 B C 1 1
        sa_out = self.sa_gate(x1,x2)  # 2 B 1 H W
        mixatt_out = ca_out.mul(sa_out)  # 2 B C H W
        return mixatt_out


#### Interactive Gated Mix Attention module for Visual Completion ####       
class IGMAVC(nn.Module):
    def __init__(self, dim, reduction=4):
        super(IGMAVC, self).__init__()                         
        #self.gate = nn.Linear(2*dim, 2*dim)
        self.MA = MixAttention(dim)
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
        B2, C2, H2, W2 = x2.shape
        assert B1 == B2 and C1 == C2 and H1 == H2 and W1 == W2, "x1 and x2 should have the same dimensions"
        x1_flat = x1.flatten(2).transpose(1, 2)  ##B HXW C
        x2_flat = x2.flatten(2).transpose(1, 2)  ##B HXW C
        
        gated_weight = self.gate(torch.cat((x1_flat, x2_flat), dim=2))  ##B HXW C
        gated_weight = gated_weight.reshape(B1, H1, W1, C1).permute(0, 3, 1, 2).contiguous() # B C H W
        
        mix_map = self.MA(x1,x2) #2 B C H W 
        
        Gated_attention_x1 = gated_weight*mix_map[0]
        Gated_attention_x2 = (1-gated_weight)*mix_map[1]
                
        out_x1 = x1 + Gated_attention_x2 * x2  # B C H W
        out_x2 = x2 + Gated_attention_x1 * x1  # B C H W
               
        return out_x1, out_x2  
    
class CrossTransAttention(nn.Module):
    def __init__(self, num_heads=4, dim=64):
        super().__init__()
        self.num_heads = num_heads
        bias=True
        self.temperature = nn.Parameter(torch.ones(self.num_heads, 1, 1))
        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim*1, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, feat_x, feat_y):
        b, c, h, w = feat_x.shape
        
        q = self.q_dwconv(self.q(feat_x))
        kv = self.kv_dwconv(self.kv(feat_y))
        k,v = kv.chunk(2, dim=1)

        # (B, C, H, W) -> (B, head, head_dim, HW)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out

class MutCrossAttention(nn.Module):
    """Mutual cross attention: HS->MS and MS->HS."""
    def __init__(self, num_heads=4, dim=64):
        super().__init__()
        self.mca = CrossTransAttention(num_heads=num_heads,dim=dim)

    def forward(self, feat_hs, feat_ms):
        feat_h2m = self.mca(feat_x=feat_hs, feat_y=feat_ms)
        feat_m2h = self.mca(feat_x=feat_ms, feat_y=feat_hs)
        return feat_h2m, feat_m2h


# Modal Complementary Guidance Module
class MCGM(nn.Module):
    def __init__(self, dim, bias):
        super(MCGM, self).__init__()
        self.in_x = nn.Conv2d(dim, dim, 3, 1, 1, bias=bias)
        self.in_y = nn.Conv2d(dim, dim, 3, 1, 1, bias=bias)

        pool_sizes = [8, 4, 2]
        self.pools_x = nn.ModuleList([nn.AvgPool2d(k, k) for k in pool_sizes])
        self.pools_y = nn.ModuleList([nn.AvgPool2d(k, k) for k in pool_sizes])
        self.convs_x = nn.ModuleList([nn.Conv2d(dim, dim, 3, 1, 1, bias=bias) for _ in pool_sizes])
        self.convs_y = nn.ModuleList([nn.Conv2d(dim, dim, 3, 1, 1, bias=bias) for _ in pool_sizes])
        self.attns = nn.ModuleList([IGMAVC(dim=dim) for _ in pool_sizes])

        self.relu = nn.GELU()
        self.sum_x = nn.Conv2d(dim, dim, 3, 1, 1, bias=bias)
        self.sum_y = nn.Conv2d(dim, dim, 3, 1, 1, bias=bias)

    def forward(self, x, y):
        x_size = x.size()
        res_x = self.in_x(x)
        res_y = self.in_y(y)
        for i in range(len(self.pools_x)):
            if i == 0:
                x_, y_ = self.attns[i](self.convs_x[i](self.pools_x[i](x)), self.convs_y[i](self.pools_y[i](y)))
            else:
                x_, y_ = self.attns[i](self.convs_x[i](self.pools_x[i](x)+x_up), self.convs_y[i](self.pools_y[i](y)+y_up))
            res_x = torch.add(res_x, F.interpolate(x_, x_size[2:], mode='bilinear', align_corners=True))
            res_y = torch.add(res_y, F.interpolate(y_, x_size[2:], mode='bilinear', align_corners=True))
            if i != len(self.pools_x) - 1:
                x_up = F.interpolate(x_, scale_factor=2, mode='bilinear', align_corners=True)
                y_up = F.interpolate(y_, scale_factor=2, mode='bilinear', align_corners=True)
        out_x = x + self.sum_x(self.relu(res_x))
        out_y = y + self.sum_y(self.relu(res_y))

        return out_x, out_y
class DownSample(nn.Module):
    def __init__(self, in_channels):
        super(DownSample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(in_channels, in_channels//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))
    def forward(self, x):
        return self.body(x)
    
class DownSample1(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(DownSample1, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(in_channels, (in_channels+s_factor)//4, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))
    def forward(self, x):
        return self.body(x)   
class UpSample(nn.Module):
    def __init__(self, in_channels):
        super(UpSample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(in_channels, in_channels * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)
    
class SkipUpSample(nn.Module):
    def __init__(self, in_channels, s_factor):    
        super(SkipUpSample, self).__init__()
        self.up = nn.Sequential(nn.Conv2d(in_channels+s_factor, in_channels*4, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))
    def forward(self, x, y):
        x = self.up(x)
        x = x + y
        return x       

class RSM(nn.Module):
    '''For residual supervision'''
    def __init__(self, n_feat, n2_feat, kernel_size, bias):
        super(RSM, self).__init__()
        self.conv_pred= nn.Conv2d(n_feat, n2_feat, kernel_size=1)  # for residual supervision
        self.conv_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(n2_feat, n_feat, kernel_size=1),
            nn.Sigmoid())

    def forward(self, x, I_up):
        rs = self.conv_pred(x)
        x_sup = rs + I_up                     
        att = self.conv_attn(rs)             
        x = x * att + x                   
        return x, x_sup
    
def conv(in_channels, out_channels, kernel_size, bias=False, stride = 1, padding = 1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding = padding, bias=bias, stride = stride)
    
class ResBlock(nn.Module):
    def __init__(self, n_feat, kernel_size, bias, act):
        super(ResBlock, self).__init__()
        modules_body = []
        modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
        modules_body.append(act)
        modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))

        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res
    
class Encoder(nn.Module):
    def __init__(self, n_feat, kernel_size, act, bias, scale_unetfeats, csff, cross=False, num_heads=[1,2,4]):
        super(Encoder, self).__init__()

        self.encoder_level1 = ResBlock(n_feat, kernel_size, bias=bias, act=act)
        self.encoder_level2 = ResBlock(n_feat+scale_unetfeats, kernel_size, bias=bias, act=act)
        self.encoder_level3 = ResBlock(n_feat+(scale_unetfeats*2), kernel_size, bias=bias, act=act)

        self.down12  = DownSample1(n_feat, scale_unetfeats)
        self.down23  = DownSample1(n_feat+scale_unetfeats, scale_unetfeats)

        if cross:
            self.image_event_transformer1 = AMoFE(channels=n_feat,num_experts=3, k=3)
            self.image_event_transformer2 = AMoFE(channels=n_feat + scale_unetfeats,num_experts=3, k=3)
            self.image_event_transformer3 = AMoFE(channels=n_feat + 2*scale_unetfeats,num_experts=3, k=3)
            
        # Cross Stage Feature Fusion (CSFF)
        if csff:
            self.csff_enc1 = nn.Conv2d(n_feat,  n_feat,  kernel_size=1, bias=bias)
            self.csff_enc2 = nn.Conv2d(n_feat + scale_unetfeats,      n_feat + scale_unetfeats,     kernel_size=1, bias=bias)
            self.csff_enc3 = nn.Conv2d(n_feat + 2 * scale_unetfeats, n_feat + 2 * scale_unetfeats, kernel_size=1, bias=bias)

            self.csff_dec1 = nn.Conv2d(n_feat,                       n_feat,                       kernel_size=1, bias=bias)
            self.csff_dec2 = nn.Conv2d(n_feat + scale_unetfeats,     n_feat + scale_unetfeats,     kernel_size=1, bias=bias)
            self.csff_dec3 = nn.Conv2d(n_feat + 2 * scale_unetfeats, n_feat + 2 * scale_unetfeats, kernel_size=1, bias=bias)

    def forward(self, x, encoder_outs=None, decoder_outs=None, msi_branch=None):
        enc1 = self.encoder_level1(x)
        if (encoder_outs is not None) and (decoder_outs is not None):
            enc1 = enc1 + self.csff_enc1(encoder_outs[0]) + self.csff_dec1(decoder_outs[0])
        if msi_branch is not None:
            mb1, mb2, mb3 = msi_branch
            enc1, gates1 = self.image_event_transformer1(enc1, mb1)

        x = self.down12(enc1)

        enc2 = self.encoder_level2(x)
        if (encoder_outs is not None) and (decoder_outs is not None):
            enc2 = enc2 + self.csff_enc2(encoder_outs[1]) + self.csff_dec2(decoder_outs[1])
        if msi_branch is not None:
            enc2, gates2 = self.image_event_transformer2(enc2, mb2)

        x = self.down23(enc2)

        enc3 = self.encoder_level3(x)
        if (encoder_outs is not None) and (decoder_outs is not None):
            enc3 = enc3 + self.csff_enc3(encoder_outs[2]) + self.csff_dec3(decoder_outs[2])
        if msi_branch is not None:
            enc3, gates3 = self.image_event_transformer3(enc3, mb3)

        if msi_branch is not None:
            return [enc1, enc2, enc3], [gates1, gates2, gates3]
        else:
            return [enc1, enc2, enc3]

class Decoder(nn.Module):
    def __init__(self, n_feat, kernel_size, act, bias, scale_unetfeats):
        super(Decoder, self).__init__()

        self.decoder_level1 = ResBlock(n_feat,                       kernel_size, bias=bias, act=act)
        self.decoder_level2 = ResBlock(n_feat + scale_unetfeats,     kernel_size, bias=bias, act=act)
        self.decoder_level3 = ResBlock(n_feat + 2 * scale_unetfeats, kernel_size, bias=bias, act=act)

        self.skip_attn1 = conv(n_feat,                   n_feat,                   kernel_size, bias=bias)
        self.skip_attn2 = conv(n_feat + scale_unetfeats, n_feat + scale_unetfeats, kernel_size, bias=bias)

        self.up21 = SkipUpSample(n_feat,                   scale_unetfeats)
        self.up32 = SkipUpSample(n_feat + scale_unetfeats, scale_unetfeats)

    def forward(self, outs):
        enc1, enc2, enc3 = outs
        dec3 = self.decoder_level3(enc3)

        x = self.up32(dec3, self.skip_attn2(enc2))
        dec2 = self.decoder_level2(x)

        x = self.up21(dec2, self.skip_attn1(enc1))
        dec1 = self.decoder_level1(x)

        return [dec1, dec2, dec3]

class DualEncoder(nn.Module):
    def __init__(self, n_feat, kernel_size, act, bias, scale_unetfeats, csff, cross=False, num_heads=[1,2,4]):
        super(DualEncoder, self).__init__()

        self.encoder_level1 = ResBlock(n_feat, kernel_size, bias=bias, act=act)
        self.encoder_level2 = ResBlock(n_feat+scale_unetfeats, kernel_size, bias=bias, act=act)
        self.encoder_level3 = ResBlock(n_feat+(scale_unetfeats*3), kernel_size, bias=bias, act=act)
        
        self.encoder_level11 = ResBlock(n_feat, kernel_size, bias=bias, act=act)
        self.encoder_level22 = ResBlock(n_feat+scale_unetfeats, kernel_size, bias=bias, act=act)
        self.encoder_level33 = ResBlock(n_feat+(scale_unetfeats*3), kernel_size, bias=bias, act=act)

        self.down12  = DownSample(n_feat)
        self.down23  = DownSample(n_feat*2)
        
        self.down121 = DownSample(n_feat)
        self.down231 = DownSample(n_feat*2)
        
        self.fusion1 = fusion(channel=n_feat)
        self.fusion2 = fusion(channel=n_feat + scale_unetfeats)
        self.fusion3 = fusion(channel=n_feat + 3*scale_unetfeats)

        if cross:
            self.image_event_transformer1 = AMoFE(channels=n_feat,num_experts=3, k=3)
            self.image_event_transformer2 = AMoFE(channels=n_feat + scale_unetfeats,num_experts=3, k=3)
            self.image_event_transformer3 = AMoFE(channels=n_feat + 2*scale_unetfeats,num_experts=3, k=3)
            
        # Cross Stage Feature Fusion (CSFF)
        if csff:
            self.csff_enc1 = nn.Conv2d(n_feat,  n_feat,  kernel_size=1, bias=bias)
            self.csff_enc2 = nn.Conv2d(n_feat + scale_unetfeats,      n_feat + scale_unetfeats,     kernel_size=1, bias=bias)
            self.csff_enc3 = nn.Conv2d(n_feat + 2 * scale_unetfeats, n_feat + 2 * scale_unetfeats, kernel_size=1, bias=bias)

            self.csff_dec1 = nn.Conv2d(n_feat,                       n_feat,                       kernel_size=1, bias=bias)
            self.csff_dec2 = nn.Conv2d(n_feat + scale_unetfeats,     n_feat + scale_unetfeats,     kernel_size=1, bias=bias)
            self.csff_dec3 = nn.Conv2d(n_feat + 2 * scale_unetfeats, n_feat + 2 * scale_unetfeats, kernel_size=1, bias=bias)

    def forward(self, x, y,encoder_outs=None, decoder_outs=None, msi_branch=None):
        enc1 = self.encoder_level1(x)
        enc11 = self.encoder_level11(y)
        encx = self.fusion1(enc1,enc11)
        
        encx1 = self.down12(encx)
        ency = self.down121(enc11)


        enc2 = self.encoder_level2(encx1)
        enc22 = self.encoder_level22(ency)
        encx1 = self.fusion2(enc2,enc22)
        
        encx11 = self.down23(encx1)
        ency1 = self.down231(enc22)
        

        enc3 = self.encoder_level3(encx11)
        enc33 = self.encoder_level33(ency1)
        encx2 = self.fusion3(enc3,enc33)
        return [encx,encx1,encx2],[enc11,enc22,enc33]
    
class Fuseblock(nn.Module):
    def __init__(self, dim, channels):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(dim, channels, kernel_size=3, stride=1, padding=1), nn.ReLU())
        self.down_conv = nn.Sequential(
            nn.Sequential(nn.Conv2d(channels, channels * 4, kernel_size=3, stride=1, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(channels * 4, channels * 2, kernel_size=3, stride=1, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(channels * 2, channels, kernel_size=3, stride=1, padding=1), nn.ReLU()),
        )

    def forward(self, x, frefus):
        x = torch.cat([x, frefus], dim=1)  # n,c,h,w
        x = self.encoder(x)
        x = self.down_conv(x)
        return x
    
class fusion(nn.Module):
    def __init__(self, channel):
        super(fusion, self).__init__()
        self.spatial = IGMAVC(channel)
        self.frequency = Frequency(channel)
        self.ffc = Fuseblock(dim=channel*2, channels=channel)
        
    def forward(self, x1, x2): 
        _,sf = self.spatial(x2, x1)
        ff = self.frequency(x1, x2)
        out = self.ffc(sf, ff)
        return out   



def fft(input):
    '''
    input: tensor of shape (batch_size, 1, height, width)
    mask: tensor of shape (height, width)
    '''
    # 执行2D FFT
    
    img_fft = torch.fft.fftn(input, dim=(-2, -1))
    amp = torch.abs(img_fft)
    pha = torch.angle(img_fft)
    
    return amp, pha


class Att_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.att = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1), nn.Sigmoid())

    def forward(self, x):
        att = self.att(x)
        x = x * att
        return x


class Sobelxy(nn.Module):
    def __init__(self, channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(Sobelxy, self).__init__()
        sobel_filter = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
        self.convx = nn.Conv2d(
            channels, channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=channels, bias=False
        )
        self.convx.weight.data.copy_(torch.from_numpy(sobel_filter))
        self.convy = nn.Conv2d(
            channels, channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=channels, bias=False
        )
        self.convy.weight.data.copy_(torch.from_numpy(sobel_filter.T))

    def forward(self, x):
        sobelx = self.convx(x)
        sobely = self.convy(x)
        x = torch.abs(sobelx) + torch.abs(sobely)
        return x


class DMRM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.ir_embed = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1), nn.ReLU())
        self.vi_embed = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1), nn.ReLU())
        self.ir_att1 = Att_Block(out_channels, out_channels)
        self.ir_att2 = Att_Block(out_channels, out_channels)
        self.vi_att1 = Att_Block(out_channels, out_channels)
        self.vi_att2 = Att_Block(out_channels, out_channels)
        self.grad_ir = Sobelxy(out_channels)
        self.grad_vi = Sobelxy(out_channels)

    def forward(self, x, y):
        x = self.ir_embed(x)
        y = self.vi_embed(y)
        # return x, y
        t = x + y
        x1 = self.ir_att1(x)
        y1 = self.vi_att1(y)
        x2 = self.ir_att2(t)
        y2 = self.vi_att2(t)
        ir_grad = self.grad_ir(x)
        vi_grad = self.grad_vi(y)
        return x1 + x2 + ir_grad, y1 + y2 + vi_grad


class Fuse_block(nn.Module):
    def __init__(self, dim, channels=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(dim, channels, kernel_size=3, stride=1, padding=1), nn.ReLU())
        self.down_conv = nn.Sequential(
            nn.Sequential(nn.Conv2d(channels, channels * 4, kernel_size=3, stride=1, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(channels * 4, channels * 2, kernel_size=3, stride=1, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(channels * 2, channels, kernel_size=3, stride=1, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(channels, 1, kernel_size=3, stride=1, padding=1), nn.Tanh()),
        )

    def forward(self, ir, vi, frefus):
        x = torch.cat([ir, vi, frefus], dim=1)  # n,c,h,w
        x = self.encoder(x)
        x = self.down_conv(x)
        return x

    


class IFFT(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

    def forward(self, amp, pha):
        real = amp * torch.cos(pha) + 1e-8
        imag = amp * torch.sin(pha) + 1e-8
        x = torch.complex(real, imag)
        x = torch.abs(torch.fft.ifftn(x, dim=(-2, -1)))
        x = torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)
        x = self.conv1(x)
        return x


class AmpFuse(nn.Module):
    def __init__(self,channel):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(channel*2, channel, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(channel, channel, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1),
        )

    def forward(self, f1, f2):
        x = torch.cat([f1, f2], dim=1)
        x = self.conv1(x)
        return x


class PhaFuse(nn.Module):
    def __init__(self,channel):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(channel*2, channel, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(channel, channel, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1),
        )

    def forward(self, f1, f2):
        x = torch.cat([f1, f2], dim=1)
        x = self.conv1(x)
        return x


class Frequency(nn.Module):
    def __init__(self,channel):
        super().__init__()
        self.ff1 = AmpFuse(channel)
        self.ff2 = PhaFuse(channel)
        self.ifft = IFFT(channel)

    def forward(self, ir, vi):
        ir_amp, ir_pha = fft(ir)
        vi_amp, vi_pha = fft(vi)
        amp = self.ff1(ir_amp, vi_amp)
        pha = self.ff2(ir_pha, vi_pha)
        frefus = self.ifft(amp, pha)
        frefus = frefus + ir 
        
        return frefus
    
class ConvLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False):
        super(ConvLayer, self).__init__()
        reflection_padding = int(np.floor(kernel_size / 2))
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.dropout = nn.Dropout2d(p=0.5)
        self.is_last = is_last

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        if self.is_last is False:
            out = F.relu(out, inplace=True)
        return out
    
class edge(nn.Module):
    def __init__(self,in_channels):
        super(edge,self).__init__()
        self.guidance1_conv1 = ConvLayer(64,in_channels,3,1)
        self.guidance1_conv2 = ConvLayer(in_channels,in_channels,3,1)
        self.pool = nn.MaxPool2d(1,1)
        self.guidance1_conv5 = ConvLayer(2,in_channels,3,1)
        
    def forward(self,x,g):
        conv1 = self.guidance1_conv1(g)
        edge_1 = self.guidance1_conv2(self.pool(conv1))
        edge_feature_1 = edge_1 * x
        edge_feature_1_avgpool = torch.mean(edge_feature_1,dim=1,keepdim=True)  
        edge_feature_1_maxpool,_ = torch.max(edge_feature_1,dim=1,keepdim=True)
        edge_enhance_1 = self.guidance1_conv5(torch.cat([edge_feature_1_avgpool,edge_feature_1_maxpool],1))
        return edge_enhance_1 * x
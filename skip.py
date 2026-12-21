import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from fairscale.nn import checkpoint_wrapper
import numpy as np
from functools import partial
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs.arch_util import to_2tuple, trunc_normal_
import torch.nn.functional as F
from common import *
from fusion import FuseNet
from semantic_encoder import SPMM, semantic_encoder_gelu,HighLevelAttention
from adaptive.CTrans import *
from adaptive.common import Scale, ConvBNReLU2D, PatchEmbed_mamba, PatchUnEmbed_mamba, UpSampler
from typing import  Callable
from adaptive.irmamba import SS2D, CAB
from einops import rearrange

class LayerNormFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps

        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)

        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(
            dim=0), None


class LayerNorm2d(nn.Module):

    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0., kernel_size=3):
        super().__init__()
        dw_channel = c * DW_Expand
        self.linear = nn.Linear(c,c//2)
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1,
                               bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=kernel_size, padding=1, stride=1,
                               groups=dw_channel,
                               bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True)

        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1,
                               bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp
        #x_size = (inp.shape[2],inp.shape[3])
        #inp = rearrange(inp,'b c h w->b (h w) c')
        #inp = self.linear(inp)
        #inp = rearrange(inp,'b (h w) c->b c h w',h=x_size[0],w=x_size[1])
        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma
class VSSBlock(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            expand: float = 2.,
            is_light_sr: bool = False,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state, expand=expand, dropout=attn_drop_rate, **kwargs)

        self.skip_scale = nn.Parameter(torch.ones(hidden_dim))

        self.conv_blk = CAB(hidden_dim, is_light_sr, compress_ratio=2, squeeze_factor=4)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.ones(hidden_dim))

        self.patch_embed = PatchEmbed_mamba(in_chans=hidden_dim, embed_dim=hidden_dim, norm_layer=nn.LayerNorm)
        self.patch_unembed = PatchUnEmbed_mamba(in_chans=hidden_dim, embed_dim=hidden_dim)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x * self.skip_scale + self.self_attention(self.ln_1(x))

        conv_x = self.conv_blk(self.ln_2(x).permute(0, 3, 1, 2).contiguous())
        x = x * self.skip_scale2 + conv_x.permute(0, 2, 3, 1).contiguous()

        return x.permute(0, 3, 1, 2)


def nearest_multiple_of_16(n):
    if n % 16 == 0:
        return n
    else:
        lower_multiple = (n // 16) * 16
        upper_multiple = lower_multiple + 16

        if (n - lower_multiple) < (upper_multiple - n):
            return lower_multiple
        else:
            return upper_multiple


class dwconv(nn.Module):
    def __init__(self, hidden_features, kernel_size=5):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=kernel_size, stride=1,
                      padding=(kernel_size - 1) // 2, dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = dwconv(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.fc2(x)
        return x


class MSDWConv(nn.Module):

    def __init__(self, dim, dw_sizes=(1, 3, 5, 7)):
        super().__init__()
        self.dw_sizes = dw_sizes
        self.channels = []
        self.proj = nn.ModuleList()
        for i in range(len(dw_sizes)):
            if i == 0:
                channels = dim - dim // len(dw_sizes) * (len(dw_sizes) - 1)
            else:
                channels = dim // len(dw_sizes)
            conv = nn.Conv2d(channels, channels, kernel_size=dw_sizes[i], padding=dw_sizes[i] // 2, groups=channels)
            self.channels.append(channels)
            self.proj.append(conv)

    def forward(self, x):
        x = torch.split(x, split_size_or_sections=self.channels, dim=1)
        out = []
        for i, feat in enumerate(x):
            out.append(self.proj[i](feat))
        x = torch.cat(out, dim=1)
        return x


class MSConvStar(nn.Module):

    def __init__(self, dim, mlp_ratio=2., dw_sizes=[1, 3, 5, 7]):
        super().__init__()
        self.dim = dim
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden_dim, 1)
        self.dwconv = MSDWConv(dim=hidden_dim, dw_sizes=dw_sizes)
        self.fc2 = nn.Conv2d(hidden_dim // 2, dim, 1)
        self.num_head = len(dw_sizes)
        self.act = nn.GELU()

        assert hidden_dim // self.num_head % 2 == 0

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.fc1(x)
        x = x + self.dwconv(x)
        x1, x2 = x.chunk(2, dim=1)
        x = self.act(x1) * x2
        x = self.fc2(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        return x


def window_partition(x, window_size):
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)

    return windows


def window_reverse(windows, window_size, h, w):
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)

    return x


class PSA(nn.Module):

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.permuted_window_size = (window_size[0] // 2, window_size[1] // 2)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.permuted_window_size[0] - 1) * (2 * self.permuted_window_size[1] - 1),
                        num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise aligned relative position index for each token inside the window
        coords_h = torch.arange(self.permuted_window_size[0])
        coords_w = torch.arange(self.permuted_window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.permuted_window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.permuted_window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.permuted_window_size[1] - 1
        aligned_relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        aligned_relative_position_index = aligned_relative_position_index.reshape \
            (self.permuted_window_size[0], self.permuted_window_size[1], 1, 1,
             self.permuted_window_size[0] * self.permuted_window_size[1]).repeat(1, 1, 2, 2, 1) \
            .permute(0, 2, 1, 3, 4).reshape(4 * self.permuted_window_size[0] * self.permuted_window_size[1],
                                            self.permuted_window_size[0] * self.permuted_window_size[1])  # FN*FN,WN*WN
        self.register_buffer('aligned_relative_position_index', aligned_relative_position_index)
        # compresses the channel dimension of KV
        self.kv = nn.Linear(dim, dim // 2, bias=qkv_bias)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):

        b_, n, c = x.shape
        # compress the channel dimension of KV :(num_windows*b, num_heads, n//4, c//num_heads)
        kv = self.kv(x).reshape(b_, self.permuted_window_size[0], 2, self.permuted_window_size[1], 2, 2,
                                c // 4).permute(0, 1, 3, 5, 2, 4, 6).reshape(b_, n // 4, 2, self.num_heads,
                                                                             c // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        # keep the channel dimension of Q: (num_windows*b, num_heads, n, c//num_heads)
        q = self.q(x).reshape(b_, n, 1, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)[0]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))  # (num_windows*b, num_heads, n, n//4)

        relative_position_bias = self.relative_position_bias_table[self.aligned_relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.permuted_window_size[0] * self.permuted_window_size[1],
            -1)  # (n, n//4)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # (num_heads, n, n//4)
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n // 4) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n // 4)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class ATDTransformerLayer(nn.Module):  # ATDTransformer

    def __init__(self,
                 dim,
                 input_resolution,
                 idx,
                 num_heads,
                 num_tokens,
                 reducted_dim,
                 mlp_ratio,
                 convffn_kernel_size,
                 window_size=8,
                 shift_size=0,
                 dw_sizes=(1, 3, 5, 7),
                 act_layer=nn.GELU,
                 is_last=False,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop=0.,
                 drop=0.,
                 norm_layer=nn.LayerNorm,
                 use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.use_checkpoint = use_checkpoint
        self.num_tokens = num_tokens
        self.reducted_dim = reducted_dim
        self.window_size = window_size
        self.permuted_window_size = window_size // 2
        self.mlp_ratio = mlp_ratio
        self.is_last = is_last
        self.shift_size = shift_size
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size
        self.num_heads = num_heads
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.softmax = nn.Softmax(dim=-1)
        self.sigmoid = nn.Sigmoid()
        if self.shift_size > 0:
            attn_mask = self.calculate_mask(self.input_resolution)
        else:
            attn_mask = None
        self.register_buffer('attn_mask', attn_mask)

        if not is_last:
            self.norm3 = nn.InstanceNorm1d(num_tokens, affine=True)
            self.sigma = nn.Parameter(torch.zeros([num_tokens, 1]), requires_grad=True)

        self.attn_psa = PSA(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop)
        self.convffn = MSConvStar(dim, mlp_ratio=mlp_ratio, dw_sizes=dw_sizes)

    def calculate_mask(self, x_size):
        # calculate mask for original windows
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))  # 1 h w 1
        h_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -self.shift_size), slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nw, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        # calculate mask for permuted windows
        h, w = x_size
        permuted_window_mask = torch.zeros((1, h // 2, w // 2, 1))  # 1 h w 1
        h_slices = (slice(0, -self.permuted_window_size), slice(-self.permuted_window_size,
                                                                -self.shift_size // 2),
                    slice(-self.shift_size // 2, None))
        w_slices = (slice(0, -self.permuted_window_size), slice(-self.permuted_window_size,
                                                                -self.shift_size // 2),
                    slice(-self.shift_size // 2, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                permuted_window_mask[:, h, w, :] = cnt
                cnt += 1

        permuted_windows = window_partition(permuted_window_mask, self.permuted_window_size)
        permuted_windows = permuted_windows.view(-1, self.permuted_window_size * self.permuted_window_size)
        # calculate attention mask
        attn_mask = mask_windows.unsqueeze(2) - permuted_windows.unsqueeze(1)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x, x_size):
        h, w = x_size
        shortcut = x
        x = self.norm1(x)
        b, N, c = x.shape
        x = x.view(b, h, w, c)  # b h w c
        window_size = self.window_size

        pad_r = (window_size - w % window_size) % window_size
        pad_b = (window_size - h % window_size) % window_size

        H_padded, W_padded = h + pad_b, w + pad_r

        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)

        if self.shift_size > 0:
            if self.input_resolution == x_size and pad_r == 0 and pad_b == 0:
                attn_windows = self.attn_psa(x_windows, mask=self.attn_mask)
            else:
                attn_mask = self.calculate_mask((H_padded, W_padded)).to(x.device)
                attn_windows = self.attn_psa(x_windows, mask=attn_mask)
        else:
            attn_windows = self.attn_psa(x_windows, mask=None)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, H_padded, W_padded)

        if self.shift_size > 0:
            attn_psa_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_psa_x = shifted_x
        if pad_r > 0 or pad_b > 0:
            attn_psa_x = attn_psa_x[:, :h, :w, :].contiguous()

        x_psa = attn_psa_x.view(b, h * w, c)  # b hw c

        x = shortcut + x_psa
        x = x.view(b, h, w, c)
        # FFN
        # x = x + self.convffn(self.norm2(x), x_size)
        x = x + self.convffn(self.norm2(x))  # b hw c
        #x = rearrange(x,'b h w c->b c h w')
        x = x.view(b, h * w, c)  # b hw c

        return x


class AttenBlocks(nn.Module):  # Basicblock

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads,
                 idx,
                 num_tokens,
                 convffn_kernel_size,
                 window_size,
                 reducted_dim,
                 dw_sizes=(1, 3, 5, 7),
                 mlp_ratio=4.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,global_ratio=0.25, local_ratio=0.5, d_state=16, expand=2):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.idx = idx
        self.layers = nn.ModuleList()
        self.scale = Scale(1)
        self.linear = nn.Linear(dim*2,dim)

        self.global_channels = nearest_multiple_of_16(int(global_ratio * dim))
        #if self.global_channels + int(local_ratio * dim) > dim:
            #self.local_channels = dim - self.global_channels
        #else:
        self.local_channels = int(local_ratio * dim)
        #self.identity_channels = self.dim - self.global_channels - self.local_channels

        # build blocks
        for i in range(depth):
            self.layers.append(
                ATDTransformerLayer(
                    dim=self.local_channels,
                    idx=i,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    num_tokens=num_tokens,
                    convffn_kernel_size=convffn_kernel_size,
                    dw_sizes=dw_sizes,
                    window_size=window_size,
                    shift_size=0 if i == 0 else window_size // 2,
                    reducted_dim=reducted_dim,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    is_last=i == depth - 1,
                )
            )

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None
        if self.global_channels != 0:
            self.global_op = nn.Sequential(*[
                VSSBlock(hidden_dim=self.global_channels, d_state=d_state, expand=expand) for _ in range(depth)
            ])
        else:
            self.global_op = nn.Identity()
        #self.proj = nn.Sequential(*[NAFBlock(dim*2) for _ in range(depth)])

    def forward(self, x, x_size):
        x1 = rearrange(x,'b (h w) c->b c h w',h=x_size[0],w=x_size[1])
        #x1= x
        x1 = self.global_op(x1) 
        for layer in self.layers:
            idx_checkpoint = 4
            if self.use_checkpoint and self.idx < idx_checkpoint:
                layer = checkpoint_wrapper(layer, offload_to_cpu=False)
            #x2 = rearrange(x,'b c h w->b (h w) c')
            x2 = layer(x, x_size)
        x2 = rearrange(x2,'b (h w) c->b c h w',h=x_size[0],w=x_size[1])
        #x = self.proj(torch.cat([x1, x2], dim=1))
        x = x1 + x2
        x = rearrange(x,'b c h w->b (h w) c')
        x = self.linear(x)
        x = rearrange(x,'b (h w) c->b c h w',h=x_size[0],w=x_size[1])
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class FG(nn.Module):  # ATDB

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads,
                 idx,
                 num_tokens,
                 reducted_dim,
                 global_ratio, local_ratio, d_state, expand,
                 convffn_kernel_size,
                 window_size,
                 dw_sizes=(1, 3, 5, 7),
                 mlp_ratio=4.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 img_size=224,
                 patch_size=4,
                 resi_connection='1conv'):
        super(FG, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.layers = nn.ModuleList()

        self.residual_group = AttenBlocks(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            num_tokens=num_tokens,
            reducted_dim=reducted_dim,
            convffn_kernel_size=convffn_kernel_size,
            window_size=window_size,
            dw_sizes=dw_sizes,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            downsample=downsample,
            idx=idx,
            use_checkpoint=use_checkpoint,global_ratio=global_ratio, local_ratio=local_ratio, d_state=d_state, expand=expand)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == 'identity':
            self.conv = nn.Identity()

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x


class PatchEmbed(nn.Module):

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).contiguous().view(x.shape[0], self.embed_dim, x_size[0], x_size[1])  # b Ph*Pw c
        return x


class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x, x_size):
        # h,w = self.input_resolution
        h, w = x_size
        b, seq_len, c = x.shape

        assert seq_len == h * w
        assert h % 2 == 0 and w % 2 == 0, f"x size ({h}x{w}) are not even."

        x = x.view(b, h, w, c)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(b, -1, 4 * c)

        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchExpand(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x, x_size):
        # h,w = self.input_resolution
        h, w = x_size
        b, seq_len, c = x.shape
        assert seq_len == h * w, "input feature has wrong size"

        x = self.expand(x)
        b, seq_len, c = x.shape
        assert seq_len == h * w

        x = x.view(b, h, w, c)
        x = x.view(b, h, w, 2, 2, c // 4)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, h * 2, w * 2, c // 4)
        x = self.norm(x)
        return x


class Upsample(nn.Sequential):

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. ' 'Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


@ARCH_REGISTRY.register()
class FW_SAT(nn.Module):

    def __init__(self,
                 img_size=256,
                 patch_size=1,
                 in_chans=4,
                 out_chans=1,
                 embed_dim=32,
                 depths=(2, 2, 4, 4),
                 num_heads=(2, 4, 8, 16),
                 num_tokens=64,
                 reducted_dim=4,
                 window_size=8,
                 dw_sizes=(1, 3, 5, 7),
                 img_range=1.,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 vis = False,
                 drop_rate=0.,
                 norm_layer=nn.LayerNorm,
                 convffn_kernel_size=5,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=1,
                 input_upscale=8,
                 upsampler='pixelshuffle',
                 resi_connection='1conv',
                 **kwargs):
        super().__init__()
        local_ratios = [1,1,1,1]
        global_ratios = [1,1,1,1]
        num_in_ch = in_chans
        num_out_ch = out_chans
        num_feat = 64
        self.img_range = img_range
        self.img_size = img_size
        self.patch_size = patch_size
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.input_upscale = input_upscale
        self.upsampler = upsampler
        self.window_size = window_size

        # ------------------------- 1, shallow feature extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)
        # ------------------------- 2, deep feature extraction ------------------------- #
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        self.gradnet = GCM(n_feats=num_tokens // 2, scale=2)
        self.conv_grad_inv = nn.Conv2d(num_tokens // 2, embed_dim, 3, 1, 1)

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        shared_dim = 128  # 共享特征空间维度
        fuse_dim = 16  # FuseNet输出通道（prior融合后）
        latent_dim = embed_dim * 8  # latent层输出维度（通常是encoder最深层）

        # FuseNet → Shared Space
        self.fuse_proj = nn.Sequential(
            nn.Linear(1, shared_dim),
            nn.GELU(),
            nn.Linear(shared_dim, shared_dim)
        )

        # Encoder latent → Shared Space
        self.encoder_proj = nn.Sequential(
            nn.Linear(latent_dim, shared_dim),
            nn.GELU(),
            nn.Linear(shared_dim, shared_dim)
        )
        self.concat_linear_level5 = nn.Linear(int(embed_dim * 2 ** 4) + embed_dim,
                                              int(embed_dim * 2 ** 4))
        self.concat_linear_level4 = nn.Linear(int(embed_dim * 2 ** 3) +embed_dim,
                                              int(embed_dim * 2 ** 3))

        self.encoder_level1 = FG(dim=embed_dim * 2 ** 0,
                                 input_resolution=(patches_resolution[0], patches_resolution[1]), depth=depths[0],
                                 num_heads=num_heads[0], idx=0, num_tokens=num_tokens,
                                 convffn_kernel_size=convffn_kernel_size,
                                 window_size=window_size, dw_sizes=dw_sizes, mlp_ratio=mlp_ratio,
                                 reducted_dim=reducted_dim, global_ratio=global_ratios[0], local_ratio=local_ratios[0], d_state=16, expand=2,qkv_bias=qkv_bias,
                                 norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint,
                                 img_size=img_size, patch_size=patch_size, resi_connection=resi_connection)
        self.down1_2 = PatchMerging(input_resolution=(patches_resolution[0], patches_resolution[1]), dim=embed_dim,
                                    norm_layer=norm_layer)
        self.encoder_level2 = FG(dim=embed_dim * 2 ** 1,
                                 input_resolution=(patches_resolution[0] // 2, patches_resolution[1] // 2),
                                 depth=depths[1],
                                 num_heads=num_heads[1], idx=1, num_tokens=num_tokens,
                                 convffn_kernel_size=convffn_kernel_size,
                                 window_size=window_size, dw_sizes=dw_sizes, mlp_ratio=mlp_ratio,
                                 reducted_dim=reducted_dim,global_ratio=global_ratios[1], local_ratio=local_ratios[1], d_state=16, expand=2, qkv_bias=qkv_bias,
                                 norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint,
                                 img_size=img_size // 2, patch_size=patch_size, resi_connection=resi_connection)
        self.down2_3 = PatchMerging(input_resolution=(patches_resolution[0] // 2, patches_resolution[1] // 2),
                                    dim=embed_dim * 2,
                                    norm_layer=norm_layer)
        self.encoder_level3 = FG(dim=embed_dim * 2 ** 2,
                                 input_resolution=(patches_resolution[0] // 4, patches_resolution[1] // 4),
                                 depth=depths[2],
                                 num_heads=num_heads[2], idx=2, num_tokens=num_tokens,
                                 convffn_kernel_size=convffn_kernel_size,
                                 window_size=window_size, dw_sizes=dw_sizes, mlp_ratio=mlp_ratio,
                                 reducted_dim=reducted_dim, global_ratio=global_ratios[2], local_ratio=local_ratios[2], d_state=16, expand=2, qkv_bias=qkv_bias,
                                 norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint,
                                 img_size=img_size // 4, patch_size=patch_size, resi_connection=resi_connection)
        self.down3_4 = PatchMerging(input_resolution=(patches_resolution[0] // 4, patches_resolution[1] // 4),
                                    dim=embed_dim * 4,
                                    norm_layer=norm_layer)
        self.encoder_level4 = FG(dim=int(embed_dim * 2 ** 3),
                         input_resolution=(patches_resolution[0] // 8, patches_resolution[1] // 8),
                         depth=depths[3], num_heads=num_heads[3], idx=3, num_tokens=num_tokens,
                         convffn_kernel_size=convffn_kernel_size, window_size=window_size, dw_sizes=dw_sizes,
                         mlp_ratio=mlp_ratio, reducted_dim=reducted_dim, global_ratio=global_ratios[3], local_ratio=local_ratios[3], d_state=16, expand=2, qkv_bias=qkv_bias, norm_layer=norm_layer,
                         downsample=None, use_checkpoint=use_checkpoint, img_size=img_size // 8,
                         patch_size=patch_size, resi_connection=resi_connection)
        self.up4_3 = PatchExpand(input_resolution=(patches_resolution[0] // 8, patches_resolution[1] // 8),
                                 dim=int(embed_dim * 2 ** 3), dim_scale=2, norm_layer=norm_layer)
        self.concat_linear_level3 = nn.Linear(int(embed_dim * 2 ** 2) + int(embed_dim * 2 ** 2) + embed_dim,
                                              int(embed_dim * 2 ** 2))
        self.decoder_level3 = FG(dim=int(embed_dim * 2 ** 2),
                                 input_resolution=(patches_resolution[0] // 4, patches_resolution[1] // 4),
                                 depth=depths[2],
                                 num_heads=num_heads[2], idx=3 + self.num_layers, num_tokens=num_tokens,
                                 convffn_kernel_size=convffn_kernel_size,
                                 window_size=window_size, dw_sizes=dw_sizes, mlp_ratio=mlp_ratio,
                                 reducted_dim=reducted_dim, global_ratio=global_ratios[2], local_ratio=local_ratios[2], d_state=16, expand=2, qkv_bias=qkv_bias, norm_layer=norm_layer, downsample=None,
                                 use_checkpoint=use_checkpoint, img_size=img_size // 4, patch_size=patch_size,
                                 resi_connection=resi_connection)
        self.up3_2 = PatchExpand(input_resolution=(patches_resolution[0] // 4, patches_resolution[1] // 4),
                                 dim=int(embed_dim * 2 ** 2), dim_scale=2, norm_layer=norm_layer)
        self.concat_linear_level2 = nn.Linear(int(embed_dim * 2 ** 1) + int(embed_dim * 2 ** 1) + embed_dim,
                                              int(embed_dim * 2 ** 1))
        self.decoder_level2 = FG(dim=int(embed_dim * 2 ** 1),
                                 input_resolution=(patches_resolution[0] // 2, patches_resolution[1] // 2),
                                 depth=depths[1], num_heads=num_heads[1],
                                 idx=2 + self.num_layers, num_tokens=num_tokens,
                                 convffn_kernel_size=convffn_kernel_size, window_size=window_size, dw_sizes=dw_sizes,
                                 mlp_ratio=mlp_ratio, reducted_dim=reducted_dim,global_ratio=global_ratios[1], local_ratio=local_ratios[1], d_state=16, expand=2, 
                                 qkv_bias=qkv_bias, norm_layer=norm_layer, downsample=None,
                                 use_checkpoint=use_checkpoint, img_size=img_size // 2,
                                 patch_size=patch_size, resi_connection=resi_connection)
        self.up2_1 = PatchExpand(input_resolution=(patches_resolution[0] // 2, patches_resolution[1] // 2),
                                 dim=int(embed_dim * 2 ** 1), dim_scale=2, norm_layer=norm_layer)
        self.concat_linear_level1 = nn.Linear(int(embed_dim * 2 ** 0) + int(embed_dim * 2 ** 0) + embed_dim,
                                              int(embed_dim * 2 ** 0))
        self.decoder_level1 = FG(dim=int(embed_dim * 2 ** 0),
                                 input_resolution=(patches_resolution[0], patches_resolution[1]), depth=depths[0],
                                 num_heads=num_heads[0], idx=1 + self.num_layers, num_tokens=num_tokens,
                                 convffn_kernel_size=convffn_kernel_size,
                                 window_size=window_size, dw_sizes=dw_sizes, mlp_ratio=mlp_ratio,
                                 reducted_dim=reducted_dim, global_ratio=global_ratios[0], local_ratio=local_ratios[0], d_state=16, expand=2, qkv_bias=qkv_bias,
                                 norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint,
                                 img_size=img_size, patch_size=patch_size, resi_connection=resi_connection)
        self.fusion_attn1 = FuseNet(num_features=embed_dim, reduction_ratio=4, act='PReLU', norm=None)
        self.fusion_attn2 = FuseNet(num_features=embed_dim, reduction_ratio=4, act='PReLU', norm=None)
        self.fusion_attn3 = FuseNet(num_features=embed_dim, reduction_ratio=4, act='PReLU', norm=None)
        self.fusion_attn4 = FuseNet(num_features=embed_dim, reduction_ratio=4, act='PReLU', norm=None)
        self.fusion_attn5 = FuseNet(num_features=embed_dim, reduction_ratio=4, act='PReLU', norm=None)
        self.fusion_attn6 = FuseNet(num_features=embed_dim, reduction_ratio=4, act='PReLU', norm=None)
        self.fusion_attn7 = FuseNet(num_features=embed_dim, reduction_ratio=4, act='PReLU', norm=None)
        self.spmm1 = HighLevelAttention(dim=embed_dim * 2 ** 0, num_heads=num_heads[0], bias=False, embed_dim=embed_dim,
                          LayerNorm_type="WithBias")
        self.spmm2 = HighLevelAttention(dim=embed_dim * 2 ** 1, num_heads=num_heads[1], bias=False, embed_dim=embed_dim,
                          LayerNorm_type="WithBias")
        self.spmm3 = HighLevelAttention(dim=embed_dim * 2 ** 2, num_heads=num_heads[2], bias=False, embed_dim=embed_dim,
                          LayerNorm_type="WithBias")
        self.spmm4 = HighLevelAttention(dim=embed_dim * 2 ** 3, num_heads=num_heads[3], bias=False, embed_dim=embed_dim,
                          LayerNorm_type="WithBias")

        self.spmm4_1 = HighLevelAttention(dim=embed_dim * 2 ** 4, num_heads=num_heads[3], bias=False, embed_dim=embed_dim,
                                        LayerNorm_type="WithBias")
        self.spmm5 = HighLevelAttention(dim=embed_dim * 2 ** 2, num_heads=num_heads[0], bias=False, embed_dim=embed_dim,
                                        LayerNorm_type="WithBias")
        self.spmm6 = HighLevelAttention(dim=embed_dim * 2 ** 1, num_heads=num_heads[1], bias=False, embed_dim=embed_dim,
                                        LayerNorm_type="WithBias")
        self.spmm7 = HighLevelAttention(dim=embed_dim * 2 ** 0, num_heads=num_heads[2], bias=False, embed_dim=embed_dim,
                                        LayerNorm_type="WithBias")

        self.prior = semantic_encoder_gelu(in_chans=1, embed_dim=32, block_num=4, stage=1, group=4, patch_expansion=0.5,
                                           channel_expansion=4)
        self.prior1 = semantic_encoder_gelu(in_chans=3, embed_dim=32, block_num=4, stage=1, group=4,
                                            patch_expansion=0.5, channel_expansion=4)

        self.norm = norm_layer(self.num_features)
        self.vis = vis
        self.img_size = img_size

        self.mtc = ChannelTransformer(self.vis, img_size,
                                      channel_num=[embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8],
                                      patchSize=[32,16,8,4])

        # build the last conv layer in deep feature extraction
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))
        self.conv_outputs = nn.ModuleList([
            nn.Conv2d(int(embed_dim * 2 ** 3), num_out_ch, 3, 1, 1),
            nn.Conv2d(int(embed_dim * 2 ** 2), num_out_ch, 3, 1, 1),
            nn.Conv2d(int(embed_dim * 2 ** 1), num_out_ch, 3, 1, 1),
            nn.Conv2d(int(embed_dim * 2 ** 0), num_out_ch, 3, 1, 1)
        ])

        # ------------------------- 3, high quality image reconstruction ------------------------- #
        self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x, grad_ir, high_prior, low_prior):
        x_size = (x.shape[2], x.shape[3])

        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        prior1 = self.fusion_attn1(high_prior, low_prior)
        x = self.spmm1(x,prior1)
        x1 = self.encoder_level1(x, x_size)
        x2 = self.down1_2(x1, x_size)
        prior2 = self.fusion_attn2(high_prior, low_prior)
        x2 = self.spmm2(x2, prior2)
        x2 = self.encoder_level2(x2, (x_size[0] // 2, x_size[1] // 2))
        x3 = self.down2_3(x2, (x_size[0] // 2, x_size[1] // 2))
        prior3 = self.fusion_attn3(high_prior, low_prior)
        x3 = self.spmm3(x3, prior3)
        x3 = self.encoder_level3(x3, (x_size[0] // 4, x_size[1] // 4))
        x4 = self.down3_4(x3, (x_size[0] // 4, x_size[1] // 4))
        prior4 = self.fusion_attn4(high_prior, low_prior)
        x4 = self.spmm4(x4, prior4)
        grad_ir4 = F.interpolate(grad_ir, size=(x_size[0] // 8, x_size[1] // 8), mode='bicubic', align_corners=False)
        grad_ir4 = grad_ir4.permute(0, 2, 3, 1).contiguous()
        grad_ir4 = grad_ir4.view(grad_ir4.shape[0], -1, grad_ir4.shape[-1])
        x_level4 = torch.cat([x4, grad_ir4], dim=-1)
        x_level4 = self.concat_linear_level4(x_level4)
        x_level4 = self.encoder_level4(x_level4, (x_size[0] // 8, x_size[1] // 8))
        
        # ------------------------- Decoder -------------------------
        up_x3 = self.up4_3(x_level4, (x_size[0] // 8, x_size[1] // 8))
        up_x3 = up_x3.view(up_x3.shape[0], -1, up_x3.shape[-1])
        x3 = x3.view(x3.shape[0], -1, x3.shape[-1])

        grad_ir3 = F.interpolate(grad_ir, size=(x_size[0] // 4, x_size[1] // 4), mode='bicubic', align_corners=False)
        grad_ir3 = grad_ir3.permute(0, 2, 3, 1).contiguous()
        grad_ir3 = grad_ir3.view(grad_ir3.shape[0], -1, grad_ir3.shape[-1])
        x_level3 = torch.cat([up_x3, x3, grad_ir3], dim=-1)
        x_level3 = self.concat_linear_level3(x_level3)
        x_level3 = self.decoder_level3(x_level3, (x_size[0] // 4, x_size[1] // 4))

        up_x2 = self.up3_2(x_level3, (x_size[0] // 4, x_size[1] // 4))
        up_x2 = up_x2.view(up_x2.shape[0], -1, up_x2.shape[-1])
        x2 = x2.view(x2.shape[0], -1, x2.shape[-1])

        grad_ir2 = F.interpolate(grad_ir, size=(x_size[0] // 2, x_size[1] // 2), mode='bicubic', align_corners=False)
        grad_ir2 = grad_ir2.permute(0, 2, 3, 1).contiguous()
        grad_ir2 = grad_ir2.view(grad_ir2.shape[0], -1, grad_ir2.shape[-1])
        x_level2 = torch.cat([up_x2, x2, grad_ir2], dim=-1)
        x_level2 = self.concat_linear_level2(x_level2)

        x_level2 = self.decoder_level2(x_level2, (x_size[0] // 2, x_size[1] // 2))

        up_x1 = self.up2_1(x_level2, (x_size[0] // 2, x_size[1] // 2))
        up_x1 = up_x1.view(up_x1.shape[0], -1, up_x1.shape[-1])
        x1 = x1.view(x1.shape[0], -1, x1.shape[-1])

        grad_ir1 = F.interpolate(grad_ir, size=(x_size[0], x_size[1]), mode='bicubic', align_corners=False)
        grad_ir1 = grad_ir1.permute(0, 2, 3, 1).contiguous()
        grad_ir1 = grad_ir1.view(grad_ir1.shape[0], -1, grad_ir1.shape[-1])
        x_level1 = torch.cat([up_x1, x1, grad_ir1], dim=-1)
        x_level1 = self.concat_linear_level1(x_level1)

        x_level1 = self.decoder_level1(x_level1, x_size)

        all_features = [ x_level4,x_level3, x_level2, x_level1]

        return all_features

    def forward(self, rgb, in_thermal):

        in_thermal = F.interpolate(in_thermal, scale_factor=self.input_upscale, mode='bicubic', align_corners=False)

        in_thermal = torch.clamp(in_thermal, 0, 1)

        _, grad_ir = self.gradnet(in_thermal, rgb)
        grad_ir = self.conv_grad_inv(grad_ir)
        prior = self.prior(in_thermal)
        prior1 = self.prior1(rgb)

        x = torch.cat((in_thermal, rgb), dim=1)

        x = self.conv_first(x)
        x_size = x.shape[2], x.shape[3]
        all_features = self.forward_features(x, grad_ir, prior1, prior)

        ms_output = []
        for i, feature in enumerate(all_features):
            decoder_x_size = (
            x_size[0] // (2 ** (len(all_features) - 1 - i)), x_size[1] // (2 ** (len(all_features) - 1 - i)))
            patch_unembed = PatchUnEmbed(img_size=self.img_size, patch_size=self.patch_size,
                                         embed_dim=feature.shape[-1]).to(feature.device)
            feature_img = patch_unembed(feature, decoder_x_size)
            ms_output1 = self.conv_outputs[i](feature_img)
            ms_output.append(ms_output1)
        output = ms_output[-1]
        output = output + in_thermal

        return ms_output, output

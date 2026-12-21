import torch
import torch.nn as nn
from einops import rearrange
from basicsr.utils.registry import ARCH_REGISTRY
import numbers
from torch.nn.functional import scaled_dot_product_attention
import torch.nn.functional as F
from partialconv2d import PartialConv2d
import switchable_norm as sn
from fusion import FuseNet

class MLP(nn.Module):
    def __init__(self,
                 num_patches,
                 embed_dims,
                 patch_expansion,
                 channel_expansion,
                 **kwargs):
        super(MLP, self).__init__()

        patch_mix_dims = int(patch_expansion * num_patches)
        channel_mix_dims = int(channel_expansion * embed_dims)

        self.patch_mixer = nn.Sequential(
            nn.Linear(num_patches, patch_mix_dims),
            nn.GELU(),
            nn.Linear(patch_mix_dims, num_patches),
        )

        self.channel_mixer = nn.Sequential(
            nn.Linear(embed_dims, channel_mix_dims),
            nn.GELU(),
            nn.Linear(channel_mix_dims, embed_dims),
        )

        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)

    def forward(self, x):
        x = x + self.patch_mixer(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.channel_mixer(self.norm2(x))

        return x


@ARCH_REGISTRY.register()
class semantic_encoder_gelu(nn.Module):

    def __init__(self, in_chans=6, embed_dim=64, block_num=4, stage=1, group=4, patch_expansion=0.5,
                 channel_expansion=4):
        super(semantic_encoder_gelu, self).__init__()

        # assert in_chans == int(12//stage), "in chanel size is wrong"
        self.group = group

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_chans, in_chans * 16, 7, 4, 3),
            nn.GELU(),
            nn.Conv2d(in_chans * 16, embed_dim, 3, 1, 1),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList()
        for i in range(block_num):
            block = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(embed_dim, embed_dim, 3, 1, 1))
            self.blocks.append(block)

        self.conv2 = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d((group, group))
        self.mlp = MLP(num_patches=group * group, embed_dims=embed_dim, patch_expansion=patch_expansion,
                       channel_expansion=channel_expansion)
        self.end = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            # nn.Tanh(),
        )

    def forward(self, inp_img, gt=None):
        if gt is not None:
            x = torch.cat([gt, inp_img], dim=1)
        else:
            x = inp_img

        x = self.conv1(x)
        for block in self.blocks:
            x = block(x) + x
        x = self.pool(self.conv2(x))
        H, W = x.shape[-2:]

        x = rearrange(x, 'b c h w-> b (h w) c')
        x = self.mlp(x)
        x = self.end(x)
        x = rearrange(x, 'b (h w) c->b c h w ',h=H, w=W)
        return x

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm_Without_Shape(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm_Without_Shape, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.body(x)

class HighLevelAttention(nn.Module):
    ## Semantic Prior Modulation module
    def __init__(self, dim, num_heads, bias, embed_dim, LayerNorm_type, qk_scale=None):
        super(HighLevelAttention, self).__init__()

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.norm1 = LayerNorm_Without_Shape(dim, LayerNorm_type)
        self.norm2 = LayerNorm_Without_Shape(embed_dim , LayerNorm_type)

        self.q = nn.Linear(dim, dim, bias=bias)
        self.kv = nn.Linear(embed_dim , 2 * dim, bias=bias)

        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, prior):

        #B, C, H, W = x.shape
        #x = rearrange(x, 'b c h w -> b (h w) c')
        #prior = rearrange(prior, 'b c h w -> b (h w) c')
        
        _x = self.norm1(x)

        prior = self.norm2(prior)

        q = self.q(_x)
        kv = self.kv(prior)
        k, v = kv.chunk(2, dim=-1)

        q = rearrange(q, 'b n (head c) -> b head n c', head=self.num_heads)
        k = rearrange(k, 'b n (head c) -> b head n c', head=self.num_heads)
        v = rearrange(v, 'b n (head c) -> b head n c', head=self.num_heads)

        #attn = (q @ k.transpose(-2, -1)) * self.scale
        #attn = attn.softmax(dim=-1)

        #out = (attn @ v)
        out = scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = rearrange(out, 'b head n c -> b n (head c)', head=self.num_heads)
        out = self.proj(out)

        # sum
        x = x + out
        #x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W).contiguous()


        return x


class LowLevelAttention(nn.Module):
    ## Low-level Attention module - CA_l(x_k, c_l)
    def __init__(self, dim, num_heads, bias, embed_dim, LayerNorm_type, qk_scale=None):
        super(LowLevelAttention, self).__init__()

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.norm1 = LayerNorm_Without_Shape(dim, LayerNorm_type)
        self.norm2 = LayerNorm_Without_Shape(embed_dim, LayerNorm_type)

        self.q = nn.Linear(dim, dim, bias=bias)
        self.kv = nn.Linear(embed_dim , 2 * dim, bias=bias)

        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, prior):

        _x = self.norm1(x)

        q = self.q(_x)

        kv = self.kv(prior)
        k, v = kv.chunk(2, dim=-1)

        q = rearrange(q, 'b n (head c) -> b head n c', head=self.num_heads)
        k = rearrange(k, 'b n (head c) -> b head n c', head=self.num_heads)
        v = rearrange(v, 'b n (head c) -> b head n c', head=self.num_heads)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head n c -> b n (head c)', head=self.num_heads)
        out = self.proj(out)
        # sum
        x = x + out


        return x

class FusionAttention(nn.Module):

    def __init__(self, dim, num_heads, bias, LayerNorm_type, qk_scale=None):
        super(FusionAttention, self).__init__()

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.norm_low = LayerNorm_Without_Shape(dim, LayerNorm_type)
        self.norm_high = LayerNorm_Without_Shape(dim, LayerNorm_type)

        self.q = nn.Linear(dim, dim, bias=bias)

        self.kv = nn.Linear(dim, dim * 2, bias=bias)

        self.proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, low_out, high_out):

        low_out = self.norm_low(low_out)
        high_out = self.norm_high(high_out)

        q = self.q(high_out)

        q = rearrange(q, 'b n (head c) -> b head n c', head=self.num_heads)

        kv = self.kv(low_out)
        k, v = kv.chunk(2, dim=-1)
        k = rearrange(k, 'b n (head c) -> b head n c', head=self.num_heads)
        v = rearrange(v, 'b n (head c) -> b head n c', head=self.num_heads)

        # Cross-attention
        #attn = (q @ k.transpose(-2, -1)) * self.scale
        #attn = attn.softmax(dim=-1)

        #out = (attn @ v)
        out = scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = rearrange(out, 'b head n c -> b n (head c)', head=self.num_heads)
        out = self.proj(out)

        return out


class SPMM(nn.Module):
    def __init__(self, dim, num_heads, bias, embed_dim, LayerNorm_type='WithBias', qk_scale=None):
        super(SPMM, self).__init__()
        self.low_level_attn = LowLevelAttention(dim, num_heads, bias, embed_dim, LayerNorm_type, qk_scale=qk_scale)
        self.high_level_attn = HighLevelAttention(dim, num_heads, bias, embed_dim, LayerNorm_type, qk_scale=qk_scale)

        self.fusion_attn = FuseNet(num_features=dim, reduction_ratio=4, act='PReLU', norm=None)

        self.down_ratio = 4

    def forward(self, x, high_prior, low_prior,H,W):
        low_out = self.low_level_attn(x, low_prior)

        high_out = self.high_level_attn(x, high_prior)
        low_out = rearrange(low_out, 'b (h w) c -> b c h w', h=H, w=W).contiguous()
        high_out = rearrange(high_out, 'b (h w) c -> b c h w', h=H, w=W).contiguous()

        out = self.fusion_attn(low_out, high_out)
        x = x + out


        return x



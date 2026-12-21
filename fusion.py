import torch
import switchable_norm as sn
from torch import nn
from partialconv2d import PartialConv2d
import torch.nn.functional as F
import numbers
from einops import rearrange

class ConvBNReLU2D(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, partial=False, act=None, norm=None):
        super(ConvBNReLU2D, self).__init__()
        if partial:
            self.layers = PartialConv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                                        padding=padding, dilation=dilation, groups=groups, bias=bias)
        else:
            self.layers = torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                                        padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.act = None
        self.norm = None
        if norm == 'BN':
            self.norm = torch.nn.BatchNorm2d(out_channels)
        elif norm == 'IN':
            self.norm = torch.nn.InstanceNorm2d(out_channels)
        elif norm == 'GN':
            self.norm = torch.nn.GroupNorm(2, out_channels)
        elif norm == 'WN':
            self.layers = torch.nn.utils.weight_norm(self.layers)
        elif norm == 'SN':
            self.norm = sn.SwitchNorm2d(out_channels, using_moving_average=True, using_bn=True)

        if act == 'PReLU':
            self.act = torch.nn.PReLU()
        elif act == 'SELU':
            self.act = torch.nn.SELU(True)
        elif act == 'LeakyReLU':
            self.act = torch.nn.LeakyReLU(negative_slope=0.02, inplace=True)
        elif act == 'ELU':
            self.act = torch.nn.ELU(inplace=True)
        elif act == 'ReLU':
            self.act = torch.nn.ReLU(True)
        elif act == 'Tanh':
            self.act = torch.nn.Tanh()
        elif act == 'Sigmoid':
            self.act = torch.nn.Sigmoid()
        elif act == 'SoftMax':
            self.act = torch.nn.Softmax2d()

    def forward(self, *inputs):
        if len(inputs) == 1:
            out = self.layers(inputs[0])
        else:
            out = self.layers(inputs[0], inputs[1])

        if self.norm is not None:
            out = self.norm(out)

        if self.act is not None:
            out = self.act(out)
        return out
class GateConv2D(nn.Module):
    def __init__(self, num_features):
        super(GateConv2D, self).__init__()
        self.Attention = nn.Sequential(
            nn.Conv2d(in_channels=num_features, out_channels=num_features, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        self.Feature = nn.Sequential(
            nn.Conv2d(in_channels=num_features, out_channels=num_features, kernel_size=3, padding=1),
            nn.PReLU()
        )
        self.num_features = num_features

    def forward(self, inputs):

        return self.Attention(inputs) * self.Feature(inputs)

def get_act(act):
    if act == 'PReLU':
        ret_act = torch.nn.PReLU()
    elif act == 'SELU':
        ret_act = torch.nn.SELU(True)
    elif act == 'LeakyReLU':
        ret_act = torch.nn.LeakyReLU(negative_slope=0.02, inplace=True)
    elif act == 'ELU':
        ret_act = torch.nn.ELU(inplace=True)
    elif act == 'ReLU':
        ret_act = torch.nn.ReLU(True)
    else:
        print('ACT ERROR')
        ret_act = torch.nn.ReLU(True)
    return ret_act

class ResNet(nn.Module):
    def __init__(self, num_features, act, norm):
        super(ResNet, self).__init__()
        self.layers = nn.Sequential(*[
            ConvBNReLU2D(in_channels=num_features, out_channels=num_features, kernel_size=3, stride=1, padding=1, act=act, norm=norm),
            ConvBNReLU2D(in_channels=num_features, out_channels=num_features, kernel_size=3, stride=1, padding=1, norm=norm)
        ])
        self.act = get_act(act=act)

    def forward(self, input_feature):
        return self.act(self.layers(input_feature) + input_feature)
def variance_pool(x):
    my_mean = x.mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)
    return (x - my_mean).pow(2).mean(dim=3, keepdim=False).mean(dim=2, keepdim=False).view(x.size()[0], x.size()[1], 1, 1)

def pool_func(x, pool_type=None):
    b, c = x.size()[:2]
    if pool_type == 'avg':
        ret = F.avg_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
    elif pool_type == 'max':
        ret = F.max_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
    elif pool_type == 'lp':
        ret = F.lp_pool2d(x, 2, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
    else:
        ret = variance_pool(x)
    return ret.view(b, c)
class MMAB(nn.Module):
    def __init__(self, num_features, reduction_ratio=4):
        super(MMAB, self).__init__()

        self.squeeze = ConvBNReLU2D(in_channels=num_features * 2, out_channels=num_features * 2 // reduction_ratio,
                                    kernel_size=3, act='PReLU', padding=1)

        self.excitation1 = ConvBNReLU2D(in_channels=num_features * 2 // reduction_ratio, out_channels=num_features,
                                        kernel_size=1, act='Sigmoid')
        self.excitation2 = ConvBNReLU2D(in_channels=num_features * 2 // reduction_ratio, out_channels=num_features,
                                        kernel_size=1, act='Sigmoid')

    def forward(self, depth, guidance):
        fuse_feature = self.squeeze(torch.cat((depth, guidance), 1))
        fuse_statistic = pool_func(fuse_feature, 'avg') + pool_func(fuse_feature)
        squeeze_feature = fuse_statistic.unsqueeze(2).unsqueeze(3)
        depth_out = self.excitation1(squeeze_feature)
        guidance_out = self.excitation2(squeeze_feature)
        #return (depth_out * depth).div(2), (guidance_out * guidance).div(2)
        return depth_out * depth + guidance_out * guidance

class MMAB1(nn.Module):
    def __init__(self, num_features, reduction_ratio=4):
        super(MMAB1, self).__init__()

        self.squeeze = ConvBNReLU2D(in_channels=num_features *2, out_channels=num_features * 2 // reduction_ratio,
                                    kernel_size=3, act='PReLU', padding=1)

        self.excitation1 = ConvBNReLU2D(in_channels=num_features * 2 // reduction_ratio, out_channels=num_features,
                                        kernel_size=1, act='Sigmoid')
        self.excitation2 = ConvBNReLU2D(in_channels=num_features * 2 // reduction_ratio, out_channels=num_features,
                                        kernel_size=1, act='Sigmoid')
        self.align_conv = nn.Conv2d(64, num_features, kernel_size=1)

    def forward(self, depth, guidance):
        guidance = self.align_conv(guidance)
        fuse_feature = self.squeeze(torch.cat((depth, guidance), 1))
        fuse_statistic = pool_func(fuse_feature, 'avg') + pool_func(fuse_feature)
        squeeze_feature = fuse_statistic.unsqueeze(2).unsqueeze(3)
        depth_out = self.excitation1(squeeze_feature)
        guidance_out = self.excitation2(squeeze_feature)
        #return (depth_out * depth).div(2), (guidance_out * guidance).div(2)
        return depth_out * depth + guidance_out * guidance
    
class FuseNet(nn.Module):
    def __init__(self, num_features, reduction_ratio, act, norm):
        super(FuseNet, self).__init__()
        self.bit = num_features // 32

        self.filter_conv = GateConv2D(num_features=num_features//self.bit)
        self.filter_conv1 = GateConv2D(num_features=num_features//self.bit)
        self.attention_layer = MMAB(num_features=num_features//self.bit, reduction_ratio=reduction_ratio)
        self.res_conv = ResNet(num_features=num_features//self.bit, act=act, norm=norm)
        self.conv=nn.Conv2d(in_channels=num_features*self.bit, out_channels=num_features//self.bit, kernel_size=1)
        self.conv1 = nn.Conv2d(in_channels=32, out_channels=num_features//self.bit, kernel_size=1)
        self.conv_out = nn.Conv2d(in_channels=num_features//self.bit,out_channels=num_features, kernel_size=1)


    def forward(self, in_thermal, guide):


        in_thermal=self.conv(in_thermal)

        #guide = self.conv1(guide)

        shortcut = in_thermal

        guide = self.filter_conv(guide)
        in_thermal = self.filter_conv1(in_thermal)
       
        in_thermal, guide = self.attention_layer(depth=in_thermal, guidance=guide)
        #fuse_feature = self.res_conv(in_thermal + guide)

        fuse_feature = self.res_conv( in_thermal+guide + shortcut)
        fuse_feature = self.conv_out(fuse_feature)
        fuse_feature= rearrange(fuse_feature, 'b c h w -> b (h w) c')
        #fuse_feature = self.conv_out(fuse_feature)

        return fuse_feature
class FuseNet1(nn.Module):
    def __init__(self, num_features, reduction_ratio, act, norm):
        super(FuseNet1, self).__init__()
        self.bit = num_features // 64

        self.filter_conv = GateConv2D(num_features=num_features//self.bit)
        self.filter_conv1 = GateConv2D(num_features=num_features//self.bit)
        self.attention_layer = MMAB(num_features=num_features//self.bit, reduction_ratio=reduction_ratio)
        #self.res_conv = ResNet(num_features=num_features//self.bit, act=act, norm=norm)
        self.conv=nn.Conv2d(in_channels=num_features, out_channels=num_features//self.bit, kernel_size=1)
        self.conv1 = nn.Conv2d(in_channels=32, out_channels=num_features//self.bit, kernel_size=1)
        self.conv_out = nn.Conv2d(in_channels=num_features//self.bit,out_channels=num_features, kernel_size=1)


    def forward(self, in_thermal, guide):


        in_thermal=self.conv(in_thermal)

        #guide = self.conv1(guide)

        shortcut = in_thermal

        guide = self.filter_conv(guide)
        in_thermal = self.filter_conv1(in_thermal)
       
        #in_thermal, guide = self.attention_layer(depth=in_thermal, guidance=guide)
        fuse_feature = self.attention_layer(depth=in_thermal, guidance=guide)
        #fuse_feature = self.res_conv(in_thermal + guide)
        fuse_feature = self.conv_out(fuse_feature)
        #fuse_feature= rearrange(fuse_feature, 'b c h w -> b (h w) c')

        return fuse_feature

class AttentionFusion(nn.Module):
    def __init__(self, embed_dim):
        super(AttentionFusion, self).__init__()
        self.dropout_rate = 0.1
        self.embed_dim = embed_dim
        self.embed_dim_qkv = embed_dim

        self.embedding_q = nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim_qkv),
                                         nn.Tanh(), nn.Dropout(self.dropout_rate))
        self.embedding_k = nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim_qkv),
                                         nn.Tanh(), nn.Dropout(self.dropout_rate))
        self.embedding_v = nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim_qkv),
                                         nn.Tanh(), nn.Dropout(self.dropout_rate))
        self.embedding_common = nn.Sequential(nn.Linear(self.embed_dim_qkv, self.embed_dim))
        self.softmax = nn.Softmax(dim=1)

    def q_k_v_product_attention(self, q_emb, k_emb, v_emb):
        weights = torch.bmm(q_emb, k_emb.permute(0, 2, 1))
        weights = torch.div(weights, (self.embed_dim_qkv ** 0.5))
        weights = self.softmax(weights)
        new_v_emb = weights.bmm(v_emb)
        return new_v_emb

    def forward(self, in_thermal, rgb):
        batch_size = in_thermal.size(0)
        q_emb = self.embedding_q(in_thermal)
        k_emb = self.embedding_k(rgb)
        v_emb = self.embedding_v(rgb)
        new_v_emb = self.q_k_v_product_attention(q_emb, k_emb, v_emb)
        new_features = self.embedding_common(new_v_emb)
        new_features = new_features.view(batch_size, self.embed_dim) + in_thermal
        return new_features

class FusionReducer(nn.Module):
    def __init__(self, num_inputs):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_inputs))  # learnable weights

    def forward(self, features):
        weights = torch.softmax(self.weights, dim=0)  # shape: [num_inputs]
        fused = sum(w * f for w, f in zip(weights, features))  # 权重融合
        return fused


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

class attention_fusion(nn.Module):
    def __init__(self, dim, num_heads, bias, embed_dim, LayerNorm_type, qk_scale=None):
        super(attention_fusion, self).__init__()

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.norm1 = LayerNorm_Without_Shape(dim, LayerNorm_type)
        self.norm2 = LayerNorm_Without_Shape(embed_dim , LayerNorm_type)

        self.q = nn.Linear(dim, dim, bias=bias)
        self.kv = nn.Linear(embed_dim , 2 * dim, bias=bias)

        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, prior):
        B, C, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        _x = self.norm1(x)
        prior = self.norm2(prior)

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
        #x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W).contiguous()

        return x
class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=64):
        super(MLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, mid_channels),
            nn.ReLU(True),
            nn.Linear(mid_channels, mid_channels),
            nn.ReLU(True),
            nn.Linear(mid_channels, out_channels)
        )
    def forward(self, x):
        return self.mlp(x)


def calc_mean_std(x, eps=1e-5):
    N, C = x.size()[:2]
    x_var = x.view(N, C, -1).var(dim=2) + eps
    x_std = x_var.sqrt().view(N, C, 1, 1)
    x_mean = x.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return x_mean, x_std


class calc_mean_std_learnable(nn.Module):
    def __init__(self, in_feat, out_feat, eps=1e-5):
        super(calc_mean_std_learnable, self).__init__()
        self.eps = eps
        self.std_mlp = MLP(in_feat, out_feat)
        self.mean_mlp = MLP(in_feat, out_feat)
        self.out_feat = out_feat
    def forward(self, x):
        N, C = x.size()[:2]
        x_var = x.view(N, C, -1).var(dim=2) + self.eps
        x_std = x_var.sqrt()
        x_mean = x.view(N, C, -1).mean(dim=2)
        x_std = self.std_mlp(x_std).view(N, self.out_feat, 1, 1)
        x_mean = self.mean_mlp(x_mean).view(N, self.out_feat, 1, 1)

        return x_mean, x_std


class LearnableDomainAlignment(nn.Module):
    def __init__(self, in_feat, out_feat):
        super(LearnableDomainAlignment, self).__init__()
        self.calc_msl = calc_mean_std_learnable(in_feat, out_feat)

    def forward(self, rgb, depth):
        size = rgb.size()
        depth_mean, depth_std = self.calc_msl(depth)
        rgb_mean, rgb_std = calc_mean_std(rgb)
        rgb_normalized = (rgb - rgb_mean.expand(
            size)) / rgb_std.expand(size)
        return rgb_normalized * depth_std.expand(size) + depth_mean.expand(size)

def conv1x1(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1,
                     stride=stride, padding=0, bias=True)
class LDA(nn.Module):
    def __init__(self, n_feats):
        super(LDA, self).__init__()
        # DDA
        self.LDA = LearnableDomainAlignment(n_feats, 1)
        self.conv_after_LDA = conv1x1(n_feats,n_feats)

    def forward(self, depth, rgb):

        rgb_LDA = self.LDA(rgb, depth)
        rgb_LDA = self.conv_after_LDA(rgb_LDA)
        rgb  = rgb + rgb_LDA


        return rgb

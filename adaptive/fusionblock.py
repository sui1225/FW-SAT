from .ScConv import *
from einops import rearrange, repeat
from inspect import isfunction
import torch.nn as nn
import torch.nn.functional as F
import math
from torch import einsum
#torch.cuda.set_device(1)
import clip
from clip.model import ModifiedResNet
from torch.nn.functional import scaled_dot_product_attention
import torchvision.ops as ops


class CLIP_Semantic_extractor(nn.Module):
    def __init__(self, model_name='ViT-B/16', layer_idx=9, device='cpu'):
        super().__init__()
        assert isinstance(layer_idx, int) and layer_idx >= 0, "layer_idx must be int >=0"
        self.layer_idx = layer_idx
        model, _ = clip.load(model_name, device=device)
        visual = model.visual  # VisionTransformer

        self.visual = visual

        self.register_buffer('mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

        # freeze params
        for p in self.visual.parameters():
            p.requires_grad = False

    def forward(self, x):
        B = x.shape[0]

        x_resized = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False)

        x_norm = (x_resized - self.mean) / self.std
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
        max_idx = min(self.layer_idx, len(blocks) - 1)
        for i in range(0, max_idx + 1):
            x = blocks[i](x)

        if hasattr(self.visual, "ln_post"):
            x = self.visual.ln_post(x)

        patch_tokens = x[:, 1:, :].contiguous()  # [B, N, dim]
        return patch_tokens


class SemanticFeatureExtractor(nn.Module):
    def __init__(self, input_channels=1, output_channels=256):
        super(SemanticFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, output_channels, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)  # [B, C, H, W]
        return x


class SemanticCrossAttention(nn.Module):
    def __init__(self, sem_dim, vis_dim, hidden_dim=256):
        super(SemanticCrossAttention, self).__init__()
        self.Wq = nn.Linear(sem_dim, hidden_dim)
        self.Wk = nn.Linear(vis_dim, hidden_dim)
        self.Wv = nn.Linear(vis_dim, hidden_dim)

        self.ln = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.conv_out = nn.Conv2d(hidden_dim, vis_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, S, Fv):
        B, C, H, W = Fv.shape
        n = S.shape[1]
        s_hw = int(n ** 0.5)
        S = S.transpose(1, 2).reshape(B, -1, s_hw, s_hw)  # -> [B, sem_dim, 14, 14]
        S = F.interpolate(S, size=(H, W), mode='bilinear', align_corners=False)
        M = H * W
        # Flatten visual features
        Fv_seq = Fv.flatten(2).transpose(1, 2)  # [B, M, C]
        S = S.flatten(2).transpose(1, 2)  # [B, M, sem_dim]

        # Linear projections
        Q = self.Wq(S)
        K = self.Wk(Fv_seq)
        V = self.Wv(Fv_seq)

        # Cross-attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) / (Q.shape[-1] ** 0.5)
        attn = F.softmax(attn, dim=-1)
        Fsem = torch.matmul(attn, V)  # [B, N, d]
        # Fsem = scaled_dot_product_attention(Q, K, V)
        # Fsem = scaled_dot_product_attention(Q, K, V, attn_mask=None,dropout_p=0.0,is_causal=False, enable_gqa=False)

        # Reshape back to spatial representation
        # Fsem = Fsem.transpose(1, 2).view(B, -1, H, W)
        Fsem = Fsem.transpose(1, 2).reshape(B, -1, H, W)

        Fsem = self.ln(Fsem.permute(0, 2, 3, 1))
        Fsem = self.act(Fsem)
        Fsem = self.conv_out(Fsem.permute(0, 3, 1, 2))
        Fout = self.gamma * Fsem + Fv
        return Fout


class SemanticExtractionModule(nn.Module):
    def __init__(self, sem_dim=768, vis_dim=256, hidden_dim=256):
        super(SemanticExtractionModule, self).__init__()
        self.clip_extractor = CLIP_Semantic_extractor()
        self.vis_extractor = SemanticFeatureExtractor(output_channels=vis_dim)
        self.cross_attn = SemanticCrossAttention(sem_dim, vis_dim, hidden_dim)

    def forward(self, x, y):
        S = self.clip_extractor(y)
        Fv = self.vis_extractor(x)
        Fout = self.cross_attn(S, Fv)
        return Fout


class DeconvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_stages=6):
        super().__init__()
        self.num_stages = num_stages
        current_channels = in_channels
        self.deconv_layers = nn.ModuleList()
        for i in range(self.num_stages):
            is_last_stage = (i == self.num_stages - 1)
            if is_last_stage:
                next_channels = out_channels  # 最后一个阶段输出为 out_channels
            else:
                next_channels = current_channels // 2  # 中间阶段通道数减半
            self.deconv_layers.append(self._make_deconv_layer(current_channels, next_channels))
            current_channels = next_channels

    def _make_deconv_layer(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_c, out_channels=out_c, kernel_size=4,
                               stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True))

    def forward(self, x):
        for i in range(self.num_stages):
            x = self.deconv_layers[i](x)

        return x


class ParallelBranch(nn.Module):

    def __init__(self, dim, in_channels, out_channels):
        super(ParallelBranch, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, bias=False)  # 1×1卷积
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=dim, kernel_size=1, bias=False)  # 1×1卷积

    def forward(self, x):
        x = self.prelu(self.conv1(x))
        x = self.conv2(x)
        return x


class GAPAttentionPath(nn.Module):

    def __init__(self, in_channels, mid_channels, out_channels):
        super().__init__()

        self.gap_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.PReLU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.main_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.PReLU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        gap = F.adaptive_avg_pool2d(x, 1)
        gap_out = self.gap_conv(gap)  # [B, out_channels, 1, 1]
        main_out = self.main_conv(x)  # [B, out_channels, H, W]

        gap_out_up = gap_out.expand_as(main_out)  # [B, out_channels, H, W]
        att = gap_out_up + main_out
        att = self.sigmoid(att)  # [B, out_channels, H, W]
        return att


class CAFM(nn.Module):
    def __init__(self, dim, in_channels, out_channels):
        super(CAFM, self).__init__()
        self.bit = in_channels // 32
        self.deconv = DeconvBlock(in_channels * 4 // self.bit, in_channels, num_stages=int(6 - math.log2(self.bit)))
        self.gap = ParallelBranch(dim, in_channels, out_channels)
        self.fusion = GAPAttentionPath(in_channels, dim, out_channels)
        self.prelu = nn.PReLU()
        self.conv1_1 = ParallelBranch(dim, in_channels * 2, out_channels)
        self.conv1_2 = ParallelBranch(dim, in_channels * 2, out_channels)
        self.conv1_3 = ParallelBranch(dim, in_channels * 2, out_channels)
        self.scconv = ScConv(op_channel=in_channels * 2, group_num=4, gate_treshold=0.5, alpha=1 / 2, squeeze_radio=2,
                             group_size=2, group_kernel_size=3, )

    def forward(self, x1, x2):
        shortcut = x2
        x1 = self.deconv(x1)
        if x1.shape[2:] != x2.shape[2:]:
            x1 = F.interpolate(x1, size=x2.shape[2:], mode='bilinear', align_corners=True)
        else:
            x1 = x1
        x = torch.cat([x1, x2], dim=1)
        x = self.scconv(self.prelu(self.scconv(x)))
        x1 = self.conv1_1(x)
        x2 = self.conv1_2(x)
        x3 = self.conv1_3(x)
        x2 = self.fusion(x2)
        x2 = x2 * x3
        out = x1 + x2 + shortcut
        out = rearrange(out, 'b c h w->b (h w) c')
        return out


class SPADE(nn.Module):
    def __init__(self, norm_nc, label_nc):
        super().__init__()

        param_free_norm_type = 'batch'
        ks = 3

        if param_free_norm_type == 'instance':
            self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False)
        elif param_free_norm_type == 'layer':
            self.param_free_norm = nn.LayerNorm(norm_nc)
        elif param_free_norm_type == 'batch':
            self.param_free_norm = nn.BatchNorm2d(norm_nc, affine=False)
        else:
            raise ValueError('%s is not a recognized param-free norm type in SPADE'
                             % param_free_norm_type)

        nhidden = 128

        pw = ks // 2
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(768, nhidden, kernel_size=ks, padding=pw),
            nn.ReLU()
        )
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)
        # self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, segmap):
        # normalized = self.param_free_norm(x)
        n = segmap.shape[1]
        s_hw = int(n ** 0.5)
        segmap = segmap.transpose(1, 2).reshape(x.shape[0], -1, s_hw, s_hw)  # -> [B, sem_dim, 14, 14]
        segmap = F.interpolate(segmap, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)

        out = x * (1 + gamma) + beta
        # out = x * (1 + self.alpha * gamma) + self.alpha * beta

        return out


class Semantic(nn.Module):

    def __init__(self, norm_nc, label_nc, nhidden=64):
        super().__init__()

        self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False, track_running_stats=False)

        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.mlp_gamma = nn.Sequential(
            nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_features=norm_nc)

    def forward(self, x, segmap):
        normalized = self.param_free_norm(x)
        segmap = F.interpolate(segmap, size=x.size()[2:], mode='bilinear')
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)
        out = self.bn(normalized * (1 + gamma)) + beta
        return out


class DB(nn.Module):
    def __init__(self, in_channel, d_list, inter_num):
        super(DB, self).__init__()
        self.d_list = d_list
        self.conv_layers = nn.ModuleList()
        c = in_channel
        for i in range(len(d_list)):
            dense_conv = conv_relu(in_channel=c, out_channel=inter_num, kernel_size=3, dilation_rate=d_list[i],
                                   padding=d_list[i])
            self.conv_layers.append(dense_conv)
            c = c + inter_num
        self.conv_post = conv(in_channel=c, out_channel=in_channel, kernel_size=1)

    def forward(self, x):
        t = x
        for conv_layer in self.conv_layers:
            _t = conv_layer(t)
            t = torch.cat([_t, t], dim=1)
        t = self.conv_post(t)
        return t


class CSAF(nn.Module):
    def __init__(self, in_chnls, ratio=4):
        super(CSAF, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.compress1 = nn.Conv2d(in_chnls, in_chnls // ratio, 1, 1, 0)
        self.compress2 = nn.Conv2d(in_chnls // ratio, in_chnls // ratio, 1, 1, 0)
        self.excitation = nn.Conv2d(in_chnls // ratio, in_chnls, 1, 1, 0)

    def forward(self, x0, x2, x4):
        out0 = self.squeeze(x0)
        out2 = self.squeeze(x2)
        out4 = self.squeeze(x4)
        out = torch.cat([out0, out2, out4], dim=1)
        out = self.compress1(out)
        out = F.relu(out)
        out = self.compress2(out)
        out = F.relu(out)
        out = self.excitation(out)
        out = F.sigmoid(out)
        w0, w2, w4 = torch.chunk(out, 3, dim=1)
        x = x0 * w0 + x2 * w2 + x4 * w4

        return x


class SAM(nn.Module):
    def __init__(self, in_channel, d_list, inter_num):
        super(SAM, self).__init__()
        self.basic_block = DB(in_channel=in_channel, d_list=d_list, inter_num=inter_num)
        self.basic_block_2 = DB(in_channel=in_channel, d_list=d_list, inter_num=inter_num)
        self.basic_block_4 = DB(in_channel=in_channel, d_list=d_list, inter_num=inter_num)
        self.fusion = CSAF(3 * in_channel)

    def forward(self, x):
        x_0 = x
        x_2 = F.interpolate(x, scale_factor=0.5, mode='bilinear')
        x_4 = F.interpolate(x, scale_factor=0.25, mode='bilinear')

        y_0 = self.basic_block(x_0)
        y_2 = self.basic_block_2(x_2)
        y_4 = self.basic_block_4(x_4)

        y_2 = F.interpolate(y_2, scale_factor=2, mode='bilinear')
        y_4 = F.interpolate(y_4, scale_factor=4, mode='bilinear')

        y = self.fusion(y_0, y_2, y_4)
        y = x + y

        return y


class conv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, dilation_rate=1, padding=0, stride=1):
        super(conv, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=True, dilation=dilation_rate)

    def forward(self, x_input):
        out = self.conv(x_input)
        return out


class conv_relu(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, dilation_rate=1, padding=0, stride=1):
        super(conv_relu, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=kernel_size, stride=stride,
                      padding=padding, bias=True, dilation=dilation_rate),
            nn.ReLU(inplace=True)
        )

    def forward(self, x_input):
        out = self.conv(x_input)
        return out


class FB(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.select1 = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, stride=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, stride=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.select2 = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):  # 输入 BHWC 输出 BHWC
        x = rearrange(x, 'b c h w -> b h w c')
        B, H, W, C = x.shape
        skip = x
        x = x.permute(0, 3, 1, 2).contiguous()
        y = torch.fft.rfft2(x) + 1e-8
        a = torch.abs(y)
        p = torch.angle(y)
        a = self.select1(a)
        p = self.select2(p)
        real = a * torch.cos(p)
        imag = a * torch.sin(p)
        out = torch.complex(real, imag) + 1e-8
        out = torch.fft.irfft2(out, s=(H, W), norm='backward') + 1e-8
        out = torch.abs(out) + 1e-8

        out = out.permute(0, 2, 3, 1).contiguous()
        out = out + skip
        out = rearrange(out, 'b h w c -> b c h w')

        return out


class DeformConv2d(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, bias=True, modulation=True):
        super(DeformConv2d, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.modulation = modulation

        # 1. 定义主卷积权重和偏置
        self.weight = nn.Parameter(torch.empty(outc, inc, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(outc))
        else:
            self.register_parameter('bias', None)

        # 2. 定义偏移量分支 (Offset)
        # 每个采样点对应 x, y 两个偏移，所以通道数是 2 * k * k
        self.p_conv = nn.Conv2d(inc, 2 * kernel_size * kernel_size,
                                kernel_size=3, padding=1, stride=stride)

        # 3. 定义调制项分支 (Mask)
        if modulation:
            self.m_conv = nn.Conv2d(inc, kernel_size * kernel_size,
                                    kernel_size=3, padding=1, stride=stride)

        # 4. 初始化参数 (非常关键)
        self.reset_parameters()

    def reset_parameters(self):
        # 使用 Kaiming 初始化主权重
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

        # 核心：必须将偏移和权重分支初始化为 0
        # 这样在训练初期，它的表现就像一个普通的标准卷积
        nn.init.constant_(self.p_conv.weight, 0)
        nn.init.constant_(self.p_conv.bias, 0)
        if self.modulation:
            nn.init.constant_(self.m_conv.weight, 0)
            nn.init.constant_(self.m_conv.bias, 0)

    def forward(self, x):
        # 确保输入连续，防止内存对齐问题
        x = x.contiguous()

        # 计算偏移量 (b, 18, h, w)
        offset = self.p_conv(x)

        # 计算调制项 (b, 9, h, w)
        mask = None
        if self.modulation:
            mask = torch.sigmoid(self.m_conv(x))

        # 直接调用 torchvision 优化后的 CUDA 算子
        return ops.deform_conv2d(
            input=x,
            offset=offset,
            weight=self.weight,
            bias=self.bias,
            stride=(self.stride, self.stride),
            padding=(self.padding, self.padding),
            mask=mask
        )


def channel_shuffle(x, groups):
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    # reshape
    # b, c, h, w =======>  b, g, c_per, h, w
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    # flatten
    x = x.view(batch_size, -1, height, width)
    return x


def autopad(k, p=None):  # kernel, padding
    # Pad to 'same'
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):  # ch_in, ch_out, kernel, stride, padding, groups
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))


# Local Feature Enhancement Module (LFEM)
class LFEM(nn.Module):
    def __init__(self, in_channels):
        super(LFEM, self).__init__()
        # Conv BN SiLU (CBS)

        self.CBSk1 = Conv(in_channels, in_channels, 1, 1)

        self.CBSk3 = Conv(in_channels, in_channels, 3, 1)

        self.dconv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )

        self.dfconv = DeformConv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False, modulation=True)
        self.bn = nn.BatchNorm2d(in_channels)
        self.silu = nn.SiLU()

        self.dwconv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )

        self.CBS4C = Conv(4 * in_channels, in_channels, 1, 1)

    def forward(self, x):
        rgb_fea = x  # B, C, H, W

        rgb_fea0 = self.CBSk1(rgb_fea)

        rgb_fea1 = self.CBSk3(rgb_fea0)
        rgb_fea2 = self.dconv(rgb_fea0)
        rgb_fea3 = self.silu(self.bn(self.dfconv(rgb_fea0)))
        rgb_fea4 = self.dwconv(rgb_fea0)

        rgb_fea_cat = torch.cat([rgb_fea1, rgb_fea2, rgb_fea3, rgb_fea4], dim=1)
        rgb_fea_cat = channel_shuffle(rgb_fea_cat, 32)

        new_rgb_fea = self.CBS4C(rgb_fea_cat)
        new_rgb = new_rgb_fea + rgb_fea

        return new_rgb


class Depth_conv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Depth_conv, self).__init__()
        self.depth_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=1,
            groups=in_ch
        )
        self.point_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=0,
            groups=1
        )

    def forward(self, input):
        out = self.depth_conv(input)
        out = self.point_conv(out)
        return out


class enhancement(nn.Module):
    def __init__(self, in_channels):
        super(enhancement, self).__init__()

        self.conv1 = nn.Sequential(nn.Conv2d(64, in_channels, 3, 1, 1, groups=4),
                                   nn.LeakyReLU(0.1))
        self.sigm = nn.Sigmoid()
        self.convf = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, 1),
            Depth_conv(in_channels, in_channels)
        )

    def forward(self, x, g):
        attention = self.sigm(self.conv1(g))
        x_e = self.convf(x)
        x = x + x_e * attention
        return x
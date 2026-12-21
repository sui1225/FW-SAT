import logging
import math
import torch
from torch import nn
from torch.nn.modules.utils import _pair
from mmcv.ops import ModulatedDeformConv2d, modulated_deform_conv2d
from ugsr.wavelet import dwt_init, iwt_init, DWT, IWT
logger = logging.getLogger('base')

"""
class _DCNv2(Function):

    @staticmethod
    def forward(ctx, input, offset, mask, weight, bias, stride, padding,
                dilation, deformable_groups):
        ctx.stride = _pair(stride)
        ctx.padding = _pair(padding)
        ctx.dilation = _pair(dilation)
        ctx.kernel_size = _pair(weight.shape[2:4])
        ctx.deformable_groups = deformable_groups
        output = _backend.dcn_v2_forward(
            input, weight, bias, offset, mask, ctx.kernel_size[0],
            ctx.kernel_size[1], ctx.stride[0], ctx.stride[1], ctx.padding[0],
            ctx.padding[1], ctx.dilation[0], ctx.dilation[1],
            ctx.deformable_groups)
        ctx.save_for_backward(input, offset, mask, weight, bias)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        input, offset, mask, weight, bias = ctx.saved_tensors
        grad_input, grad_offset, grad_mask, grad_weight, grad_bias = \
            _backend.dcn_v2_backward(input, weight,
                                     bias,
                                     offset, mask,
                                     grad_output,
                                     ctx.kernel_size[0], ctx.kernel_size[1],
                                     ctx.stride[0], ctx.stride[1],
                                     ctx.padding[0], ctx.padding[1],
                                     ctx.dilation[0], ctx.dilation[1],
                                     ctx.deformable_groups)

        return grad_input, grad_offset, grad_mask, grad_weight, grad_bias,\
            None, None, None, None,


dcn_v2_conv = _DCNv2.apply
"""


class DCNv2(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride,
                 padding,
                 dilation=1,
                 deformable_groups=1):
        super(DCNv2, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.deformable_groups = deformable_groups

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, *self.kernel_size))
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        stdv = 1. / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.zero_()

    def forward(self, input, offset, mask):
        assert 2 * self.deformable_groups * self.kernel_size[
            0] * self.kernel_size[1] == offset.shape[1]
        assert self.deformable_groups * self.kernel_size[0] * self.kernel_size[
            1] == mask.shape[1]
        return modulated_deform_conv2d(input, offset, mask, self.weight, self.bias,
                                       self.stride, self.padding, self.dilation, 1,
                                       self.deformable_groups)


class DCN(DCNv2):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride,
                 padding,
                 dilation=1,
                 deformable_groups=1):
        super(DCN, self).__init__(in_channels, out_channels, kernel_size,
                                  stride, padding, dilation, deformable_groups)

        channels_ = self.deformable_groups * 3 * self.kernel_size[
            0] * self.kernel_size[1]
        self.conv_offset_mask = nn.Conv2d(
            self.in_channels,
            channels_,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=True)
        self.init_offset()

    def init_offset(self):
        self.conv_offset_mask.weight.data.zero_()
        self.conv_offset_mask.bias.data.zero_()

    def forward(self, input):
        out = self.conv_offset_mask(input)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)
        return modulated_deform_conv2d(input, offset, mask, self.weight, self.bias,
                                       self.stride, self.padding, self.dilation, 1,
                                       self.deformable_groups)


class DCN_sep(DCNv2):
    '''Use other features to generate offsets and masks'''

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride,
                 padding,
                 dilation=1,
                 deformable_groups=1,
                 extra_offset_mask=True):
        super(DCN_sep,
              self).__init__(in_channels, out_channels, kernel_size, stride,
                             padding, dilation, deformable_groups)
        self.extra_offset_mask = extra_offset_mask
        channels_ = self.deformable_groups * 3 * self.kernel_size[
            0] * self.kernel_size[1]
        self.conv_offset_mask = nn.Conv2d(
            self.in_channels,
            channels_,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=True)
        self.init_offset()

    def init_offset(self):
        self.conv_offset_mask.weight.data.zero_()
        self.conv_offset_mask.bias.data.zero_()

    def forward(self, x):
        if self.extra_offset_mask:
            # x = [input, features]
            out = self.conv_offset_mask(x[1])
            x = x[0]
        else:
            out = self.conv_offset_mask(x)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)

        offset_mean = torch.mean(torch.abs(offset))
        if offset_mean > 100:
            logger.warning(
                'Offset mean is {}, larger than 100.'.format(offset_mean))
        return modulated_deform_conv2d(x, offset, mask, self.weight, self.bias,
                                       self.stride, self.padding, self.dilation, 1,
                                       self.deformable_groups)


import torch.nn.functional as F


# 步骤 3: 从小数部分生成位置编码 (PE)
def generate_pe(decimal_offset, num_freqs=8, temperature=10000.0):
    """
    Generate sinusoidal positional encoding from decimal offsets.
    Args:
        decimal_offset: Tensor of shape [B, 2, H, W] with values in [-0.5, 0.5].
        num_freqs: Number of frequency bands (L in many papers).
    Returns:
        pe: Tensor of shape [B, 2 * 2 * num_freqs, H, W].
    """
    # [B, 2, H, W] -> [B, H, W, 2]
    decimal_offset = decimal_offset.permute(0, 2, 3, 1)

    device = decimal_offset.device
    dtype = decimal_offset.dtype

    freq_bands = temperature ** (torch.arange(num_freqs, device=device, dtype=dtype) / num_freqs)
    # [1, 1, 1, 1, num_freqs]
    freq_bands = freq_bands.view(1, 1, 1, 1, -1)

    # [B, H, W, 2, 1] * [1, 1, 1, 1, num_freqs] -> [B, H, W, 2, num_freqs]
    inputs = decimal_offset.unsqueeze(-1) * freq_bands

    # [B, H, W, 2 * num_freqs]
    embedded = torch.cat([torch.sin(inputs), torch.cos(inputs)], dim=-1)
    # [B, H, W, 2 * 2 * num_freqs]
    pe = embedded.flatten(-2)

    # [B, 2 * 2 * num_freqs, H, W]
    return pe.permute(0, 3, 1, 2)

def flow_warp(x, flow, interp_mode='bilinear', padding_mode='zeros', align_corners=True):

    flow = flow.permute(0, 2, 3, 1)
    assert x.size()[-2:] == flow.size()[1:3]
    _, _, h, w = x.size()
    # create mesh grid
    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, h).type_as(x),
        torch.arange(0, w).type_as(x))
    grid = torch.stack((grid_x, grid_y), 2).float()  # W(x), H(y), 2
    grid.requires_grad = False

    vgrid = grid + flow
    # scale grid to [-1,1]
    vgrid_x = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    vgrid_scaled = torch.stack((vgrid_x, vgrid_y), dim=3)
    output = F.grid_sample(x,
                           vgrid_scaled,
                           mode=interp_mode,
                           padding_mode=padding_mode,
                           align_corners=align_corners)

    return output


class PyramidFlowPredictor(nn.Module):
    """
    一个两层的轻量级金字塔网络，用于预测单点的 pre_flow 和 pre_sim。
    """

    def __init__(self, in_channels):
        super().__init__()

        # --- [修改] 输出通道数现在是 2 (flow) 和 1 (sim) ---
        self.num_flow_channels = 2
        self.num_sim_channels = 1

        # Level 1 (Coarse): 简化为单层卷积，只预测 flow
        self.level1_predictor = nn.Conv2d(
            in_channels * 2,
            self.num_flow_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Level 0 (Fine): 简化为单层卷积，预测残差flow和similarity
        self.level0_predictor = nn.Conv2d(
            in_channels * 2,
            self.num_flow_channels + self.num_sim_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)

        self.init_weights()

    def init_weights(self):
        self.level1_predictor.weight.data.zero_()
        self.level1_predictor.bias.data.zero_()
        self.level0_predictor.weight.data.zero_()
        self.level0_predictor.bias.data.zero_()

    def forward(self, ref_feat, target_feat):
        # Level 1: Coarse Prediction
        ref_feat_l1 = self.downsample(ref_feat)
        target_feat_l1 = self.downsample(target_feat)
        concatenated_l1 = torch.cat([ref_feat_l1, target_feat_l1], dim=1)
        flow_l1 = self.level1_predictor(concatenated_l1) * 2.0

        # Upsample coarse flow to original resolution
        flow_l0_from_l1 = F.interpolate(flow_l1, scale_factor=2, mode='bilinear', align_corners=False)

        # Warp original ref_feat with the upsampled coarse flow
        warped_ref_feat_l0 = flow_warp(ref_feat, flow_l0_from_l1)

        # Level 0: Fine-grained Prediction (predicts residual)
        concatenated_l0 = torch.cat([warped_ref_feat_l0, target_feat], dim=1)
        residual_out = self.level0_predictor(concatenated_l0)

        residual_flow = residual_out[:, :self.num_flow_channels, :, :]
        pre_sim_logits = residual_out[:, self.num_flow_channels:, :, :]

        # Combine coarse and residual flows
        final_flow = flow_l0_from_l1 + residual_flow

        # Apply sigmoid to similarity
        pre_sim = torch.sigmoid(pre_sim_logits)

        return final_flow, pre_sim


class DCN_Refine_With_Prior_flow(DCNv2):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=(3, 3),
                 stride=1,
                 padding=1,
                 dilation=1,
                 deformable_groups=1,
                 max_residue_magnitude=10):
        super(DCN_Refine_With_Prior_flow, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation, deformable_groups)

        print('DCN_Refine_With_Prior_flow (Flow-based) Used!!!')
        self.max_residue_magnitude = max_residue_magnitude

        # --- [修改] 内部创建我们的 Flow 预测器 ---
        self.prior_predictor = PyramidFlowPredictor(in_channels)

        # Refinement Network 保持不变
        num_pe_channels = 2 * 2 * 8
        refine_in_channels = in_channels + in_channels + num_pe_channels
        dcn_offset_channels = self.deformable_groups * 2 * self.kernel_size[0] * self.kernel_size[1]
        dcn_mask_channels = self.deformable_groups * 1 * self.kernel_size[0] * self.kernel_size[1]
        refine_out_channels = dcn_offset_channels + dcn_mask_channels
        self.refinement_net = nn.Sequential(
            nn.Conv2d(refine_in_channels, in_channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels, refine_out_channels, 3, 1, 1)
        )

        self.init_weights()

    def init_weights(self):
        self.refinement_net[-1].weight.data.zero_()
        self.refinement_net[-1].bias.data.zero_()

    def forward(self, ref_feat, target_feat):
        # --- 1. 使用内部预测器生成先验 Flow 和 Sim ---
        # pre_flow: [b, 2, h, w], pre_sim: [b, 1, h, w]
        pre_flow, pre_sim = self.prior_predictor(ref_feat, target_feat)

        # --- 2. Warp & PE Generation (直接使用 pre_flow) ---
        flow_for_warp = pre_flow
        offset_decimal = flow_for_warp - torch.floor(flow_for_warp)
        pe_decimal = generate_pe(offset_decimal)
        warped_ref_feat = flow_warp(ref_feat, flow_for_warp)

        # --- 3. 预测残差 ---
        refinement_input = torch.cat([target_feat, warped_ref_feat, pe_decimal], dim=1)
        refinement_out = self.refinement_net(refinement_input)

        # --- 4. 组合 Priors 和 Residuals ---
        # a. 拆分
        dcn_offset_channels = self.deformable_groups * 2 * self.kernel_size[0] * self.kernel_size[1]
        residual_offset = refinement_out[:, :dcn_offset_channels, :, :]
        residual_mask_logits = refinement_out[:, dcn_offset_channels:, :, :]

        # b. 缩放 residual_offset
        if self.max_residue_magnitude:
            residual_offset = self.max_residue_magnitude * torch.tanh(residual_offset)

        # --- c. [修改] 组合 Offset ---
        # 将单点 pre_flow [b, 2, h, w] 扩展为 DCN 需要的 pre_offset [b, G*18, h, w]
        k_sq = self.kernel_size[0] * self.kernel_size[1]
        # [b, 2, h, w] -> unsqueeze -> [b, 1, 2, h, w] -> repeat -> [b, 9, 2, h, w]
        pre_offset_expanded = pre_flow.unsqueeze(1).repeat(1, k_sq, 1, 1, 1)
        # -> reshape -> [b, 18, h, w]
        b, _, _, h, w = pre_offset_expanded.size()
        pre_offset_interleaved = pre_offset_expanded.view(b, -1, h, w)
        # -> repeat -> [b, 144, h, w]
        pre_offset_reordered = pre_offset_interleaved.repeat(1, self.deformable_groups, 1, 1)

        final_offset = pre_offset_reordered + residual_offset

        # --- d. [修改] 组合 Mask ---
        # pre_sim [b, 1, h, w] 需要被 repeat 以匹配 G*K*K 的通道
        pre_sim_repeated = pre_sim.repeat(1, self.deformable_groups * k_sq, 1, 1)
        final_mask = torch.sigmoid(residual_mask_logits * pre_sim_repeated)

        # --- 5. Final DCN Call ---
        return modulated_deform_conv2d(ref_feat, final_offset, final_mask, self.weight, self.bias,
                                       self.stride, self.padding, self.dilation, 1,
                                       self.deformable_groups)

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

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

class Branch(nn.Module):
    '''
    Branch that lasts lonly the dilated convolutions
    '''
    def __init__(self, c, DW_Expand, dilation = 1):
        super().__init__()
        self.dw_channel = DW_Expand * c

        self.branch = nn.Sequential(
                       nn.Conv2d(in_channels=self.dw_channel, out_channels=self.dw_channel, kernel_size=3, padding=dilation, stride=1, groups=self.dw_channel,
                                            bias=True, dilation = dilation)
        )
    def forward(self, input):
        return self.branch(input)

class DiSpAM(nn.Module):
    def __init__(self, c, DW_Expand,dilations, extra_depth_wise):
        super().__init__()

        self.dw_channel = DW_Expand * c

        self.conv1 = nn.Conv2d(in_channels=c, out_channels=self.dw_channel, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True, dilation=1)
        self.extra_conv = nn.Conv2d(self.dw_channel, self.dw_channel, kernel_size=3, padding=1, stride=1, groups=c,
                                    bias=True, dilation=1) if extra_depth_wise else nn.Identity()
        self.branches = nn.ModuleList()
        for dilation in dilations:
            self.branches.append(Branch(self.dw_channel, DW_Expand=1, dilation=dilation))
        assert len(dilations) == len(self.branches)
        self.dw_channel = DW_Expand * c
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=self.dw_channel // 2, out_channels=self.dw_channel // 2, kernel_size=1, padding=0,
                      stride=1,
                      groups=1, bias=True, dilation=1),
        )
        self.sg1 = SimpleGate()
        self.conv3 = nn.Conv2d(in_channels=self.dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True, dilation=1)
        self.norm1 = LayerNorm2d(c)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.extra_conv(self.conv1(x))
        z = 0
        for branch in self.branches:
            z += branch(x)
        z = self.sg1(z)
        x = self.sca(z) * z
        x = self.conv3(x)
        y = inp + self.beta * x
        return y

class SpatialGuided(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.sa = DiSpAM(c=dim, DW_Expand=2, dilations=[1, 4, 9], extra_depth_wise=True)
        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.proj1 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
    def forward(self,x1,x2):
        x_sub = torch.abs(x1-x2)
        x_s = self.sa(x_sub)
        gate = self.gate(x_s)
        x11 = x1 * gate
        x11 = x11 + x1
        x11 = self.proj1(x11)

        return x11


class FreGuided(nn.Module):
    def __init__(self, channels):
        super(FreGuided, self).__init__()
        self.channels = channels
        self.pre1 = nn.Conv2d(channels, channels, kernel_size=(1, 1))
        self.pre2 = nn.Conv2d(channels, channels, kernel_size=(1, 1))
        self.amp_fuse_tpami = nn.Sequential(nn.Conv2d(2 * channels, channels, 1, 1, 0),
                                            nn.LeakyReLU(0.1, inplace=False),
                                            nn.Conv2d(channels, channels, 1, 1, 0))
        self.pha_fuse_tpami = nn.Sequential(nn.Conv2d(2 * channels, channels, 1, 1, 0),
                                            nn.LeakyReLU(0.1, inplace=False),
                                            nn.Conv2d(channels, channels, 1, 1, 0))
        self.post2 = nn.Conv2d(channels, channels, 1, 1, 0)

    def forward(self, ir1,vis1):
        _, _, H, W = ir1.shape
        vis = torch.fft.rfft2((self.pre1(vis1) + 1e-8).to(torch.float32), dim=(-2, -1))  # 可见光FFT
        ir = torch.fft.rfft2((self.pre2(ir1) + 1e-8).to(torch.float32), dim=(-2, -1))  # 红外FFT
        vis_pha = torch.angle(vis)
        vis_amp = torch.abs(vis)
        ir_amp = torch.abs(ir)
        ir_pha = torch.angle(ir)
        amp_fuse = self.amp_fuse_tpami(torch.cat([vis_amp, ir_amp], 1))
        pha_fuse = self.pha_fuse_tpami(torch.cat([vis_pha, ir_pha], 1))
        real = amp_fuse * torch.cos(pha_fuse) + 1e-8
        imag = amp_fuse * torch.sin(pha_fuse) + 1e-8
        out = torch.complex(real, imag) + 1e-8
        out = torch.fft.irfft2(out, s=(H, W), norm='backward')
        ir_out = out + ir1
        ir_out = self.post2(ir_out)
        return ir_out

class CrossDomainFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.mask_conv1 = nn.Conv2d(channels * 2, channels, 3, padding=1)
        self.mask_conv2 = nn.Conv2d(channels, channels, 3, padding=1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.ca_conv1 = nn.Conv2d(channels, channels, 1)
        self.ca_conv2 = nn.Conv2d(channels, channels, 1)

    def forward(self, F_spa, F_fre):
        M_c = torch.sigmoid(self.mask_conv2(F.relu(self.mask_conv1(torch.cat([F_spa, F_fre], dim=1)), inplace=True)))
        F_f_tilde = F_fre * M_c
        F_s_tilde = F_spa * (1 - M_c)
        Z_c = self.avg_pool(F_f_tilde + F_s_tilde)
        W_c = torch.sigmoid(self.ca_conv2(F.relu(self.ca_conv1(Z_c), inplace=True)))
        F_fused = (F_f_tilde + F_s_tilde) * W_c
        return F_fused
class DownFRG(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwt = DWT()  # 小波下采样

    def forward(self, x):
        # 使用小波变换进行下采样
        x_LL, x_HL, x_LH, x_HH = self.dwt(x)
        return x_LL, (x_HL, x_LH, x_HH)

class UpFRG(nn.Module):
    def __init__(self):
        super().__init__()
        self.iwt = IWT()  # 小波上采样

    def forward(self, x_LL, x_H):
        # 使用逆小波变换进行上采样
        x_HL, x_LH, x_HH = x_H
        x = self.iwt(torch.cat([x_LL, x_HL, x_LH, x_HH], dim=1))
        return x
    
class AlignedSpatialFrequencyFusionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        deformable_groups: int = 8,
        max_residue_magnitude: int = 10,
    ):
        super().__init__()
        self.align = DCN_Refine_With_Prior_flow(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
            deformable_groups=deformable_groups,
            max_residue_magnitude=max_residue_magnitude,
        )
        self.down_group=DownFRG()
        self.down_group1=DownFRG()
        self.up_group=UpFRG()
        self.up_group1=UpFRG()
        self.spatial_guidance = SpatialGuided(channels)
        self.frequency_guidance = FreGuided(channels)

    def forward(self, ir, vis):
        vis_align= self.align(vis, ir)
        vis_ll, vis_h = self.down_group(vis_align)
        ir_ll, ir_h = self.down_group(ir)
        ir_h = tuple(self.spatial_guidance(ir_sub, vis_sub) for ir_sub, vis_sub in zip(ir_h, vis_h))
        ir_l = self.frequency_guidance(ir_ll, vis_ll)
        ir = self.up_group(ir_l, ir_h)
        return ir,vis_align



import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.nn.init as init
from .fusion import IGMAVC,Frequency
from torch.autograd import Function
from torch.nn.functional import scaled_dot_product_attention


class Freprocess(nn.Module):
    def __init__(self, channels):
        super(Freprocess, self).__init__()
        self.pre1 = nn.Conv2d(channels,channels,1,1,0)
        self.pre2 = nn.Conv2d(channels,channels,1,1,0)
        self.amp_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.pha_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.post = nn.Conv2d(channels,channels,1,1,0)

    def forward(self, msf, panf):

        _, _, H, W = msf.shape
        msF = torch.fft.rfft2(self.pre1(msf)+1e-8, norm='backward')
        panF = torch.fft.rfft2(self.pre2(panf)+1e-8, norm='backward')
        msF_amp = torch.abs(msF)
        msF_pha = torch.angle(msF)
        panF_amp = torch.abs(panF)
        panF_pha = torch.angle(panF)
        amp_fuse = self.amp_fuse(torch.cat([msF_amp,panF_amp],1))
        pha_fuse = self.pha_fuse(torch.cat([msF_pha,panF_pha],1))

        real = amp_fuse * torch.cos(pha_fuse)+1e-8
        imag = amp_fuse * torch.sin(pha_fuse)+1e-8
        out = torch.complex(real, imag)+1e-8
        out = torch.abs(torch.fft.irfft2(out, s=(H, W), norm='backward'))

        return self.post(out)


class SpaFre(nn.Module):
    def __init__(self, channels):
        super(SpaFre, self).__init__()
        self.panprocess = nn.Conv2d(channels,channels,3,1,1)
        self.panpre = nn.Conv2d(channels,channels,1,1,0)
        self.spa_process = IGMAVC(dim=channels,reduction=4)
        self.fre_process = Freprocess(channels)
        self.spa_att = nn.Sequential(nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1, bias=True),
                                     nn.LeakyReLU(0.1),
                                     nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1, bias=True),
                                     nn.Sigmoid())
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.contrast = stdv_channels
        self.cha_att = nn.Sequential(nn.Conv2d(channels * 2, channels // 2, kernel_size=1, padding=0, bias=True),
                                     nn.LeakyReLU(0.1),
                                     nn.Conv2d(channels // 2, channels * 2, kernel_size=1, padding=0, bias=True),
                                     nn.Sigmoid())
        self.post = nn.Conv2d(channels * 2, channels, 3, 1, 1)

    def forward(self, ir, vi):  #, i
        #panpre = self.panprocess(pan)
        #panf = self.panpre(panpre)
        vi1,ir1 = self.spa_process(vi,ir)
        frefuse = self.fre_process(ir,vi)
        spa_map = self.spa_att(ir1-frefuse)
        spa_res = frefuse*spa_map+ir1
        cat_f = torch.cat([spa_res,frefuse],1)
        cha_res =  self.post(self.cha_att(self.contrast(cat_f) + self.avgpool(cat_f))*cat_f)
        out = cha_res+ir

        return out
 
def mean_channels(F):
    assert(F.dim() == 4)
    spatial_sum = F.sum(3, keepdim=True).sum(2, keepdim=True)
    return spatial_sum / (F.size(2) * F.size(3))
   
def stdv_channels(F):
    assert(F.dim() == 4)
    F_mean = mean_channels(F)
    F_variance = (F - F_mean).pow(2).sum(3, keepdim=True).sum(2, keepdim=True) / (F.size(2) * F.size(3))
    return F_variance.pow(0.5)



class FrequencyLoss(nn.Module):
    def __init__(self):
        super(FrequencyLoss, self).__init__()
        self.l1_loss = nn.L1Loss()
        
    def get_frequency_spectra(self, x):
       
        x_fft = torch.fft.fft2(x, dim=(-2, -1))
       
        amplitude = torch.abs(x_fft)

       
        phase = torch.angle(x_fft)

        return amplitude, phase

    def forward(self, output,GT):
      
        amp_H, pha_H = self.get_frequency_spectra(output)
        
        amp_GT, pha_GT = self.get_frequency_spectra(GT)

        loss_amplitude = self.l1_loss(amp_H, amp_GT)
       
        loss_phase = self.l1_loss(pha_H, pha_GT)

       
        loss_fre = loss_amplitude + loss_phase

        return loss_fre

class Attention(nn.Module):
    def __init__(self, channel, head_channel, dropout):
        super(Attention, self).__init__()
        self.head_channel, self.channel = head_channel, channel
        self.q = nn.Sequential(
            nn.LayerNorm(channel),
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.k = nn.Sequential(
            nn.LayerNorm(channel),
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.v = nn.Sequential(
            nn.LayerNorm(channel),
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.scale = head_channel ** 0.5
        self.num_head = channel // self.head_channel
        self.mlp_1 = nn.Sequential(
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )
        self.mlp_2 = nn.Sequential(
            nn.Linear(channel, channel * 2, bias=True),
            nn.LeakyReLU(0.01),
            nn.Linear(channel * 2, channel, bias=True),
            nn.Dropout(dropout),
        )

    def forward(self, q, k, v):
        B, q_C, H, W = q.shape
        _, v_C, _, _ = v.shape
        seq_len = H * W
        q_flat = q.permute(0, 2, 3, 1).reshape(B, seq_len, q_C)
        k_flat = k.permute(0, 2, 3, 1).reshape(B, seq_len, q_C) # 假设 q, k 的通道数 q_C 相同
        v_flat = v.permute(0, 2, 3, 1).reshape(B, seq_len, v_C)
        
        q_mapped = self.q(q_flat)
        k_mapped = self.k(k_flat)
        v_mapped = self.v(v_flat)
        v_attn_intermediate = v_mapped 

        q_attn = q_mapped.reshape(B, seq_len, self.num_head, self.head_channel).permute(0, 2, 1, 3)
        k_attn = k_mapped.reshape(B, seq_len, self.num_head, self.head_channel).permute(0, 2, 1, 3) 
        v_attn = v_attn_intermediate.reshape(B, seq_len, self.num_head, self.head_channel).permute(0, 2, 1, 3) 
        x_attn_output = scaled_dot_product_attention(
            query=q_attn, 
            key=k_attn, 
            value=v_attn, 
            attn_mask=None, 
            dropout_p=0.085 
        )
        
        x = x_attn_output.permute(0, 2, 1, 3).reshape(B, seq_len, v_C)
        v_reshaped = v_attn_intermediate.permute(0, 2, 1).reshape(B, v_C, H, W)
        mlp1_output = self.mlp_1(x).permute(0, 2, 1).reshape(B, v_C, H, W)
        rs1 = v_reshaped + mlp1_output
        
        rs1_flat = rs1.permute(0, 2, 3, 1).reshape(B, seq_len, v_C)
        rs2 = rs1 + self.mlp_2(rs1_flat).permute(0, 2, 1).reshape(B, v_C, H, W)
        return rs2
    
class DWT_Function(Function):
    @staticmethod
    def forward(ctx, x, w_ll, w_lh, w_hl, w_hh):
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape

        dim = x.shape[1]
        x_ll = torch.nn.functional.conv2d(x, w_ll.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_lh = torch.nn.functional.conv2d(x, w_lh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hl = torch.nn.functional.conv2d(x, w_hl.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hh = torch.nn.functional.conv2d(x, w_hh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return x

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
            _, C, _, _ = ctx.shape
            dx_ll, dx_lh, dx_hl, dx_hh = dx[:, :C], dx[:, C:C * 2], dx[:, C * 2:C * 3], dx[:, C * 3:]

            dx_x_ll = torch.nn.functional.conv_transpose2d(dx_ll, w_ll.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            dx_x_lh = torch.nn.functional.conv_transpose2d(dx_lh, w_lh.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            dx_x_hl = torch.nn.functional.conv_transpose2d(dx_hl, w_hl.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            dx_x_hh = torch.nn.functional.conv_transpose2d(dx_hh, w_hh.expand(C, -1, -1, -1) * 4, stride=2, groups=C)
            return dx_x_ll + dx_x_lh + dx_x_hl + dx_x_hh, None, None, None, None
        else:
            return dx, None, None, None, None


class DWT_2D(nn.Module):
    def __init__(self):
        super(DWT_2D, self).__init__()
        w_ll = torch.tensor([[[[0.25, 0.25], [0.25, 0.25]]]], dtype=torch.float32, requires_grad=False)
        w_lh = torch.tensor([[[[0.25, 0.25], [-0.25, -0.25]]]], dtype=torch.float32, requires_grad=False)
        w_hl = torch.tensor([[[[0.25, -0.25], [0.25, -0.25]]]], dtype=torch.float32, requires_grad=False)
        w_hh = torch.tensor([[[[0.25, -0.25], [-0.25, 0.25]]]], dtype=torch.float32, requires_grad=False)

        self.register_buffer('w_ll', w_ll)
        self.register_buffer('w_lh', w_lh)
        self.register_buffer('w_hl', w_hl)
        self.register_buffer('w_hh', w_hh)

        self.w_ll = w_ll.to(dtype=torch.float32)
        self.w_lh = w_lh.to(dtype=torch.float32)
        self.w_hl = w_hl.to(dtype=torch.float32)
        self.w_hh = w_hh.to(dtype=torch.float32)

    def forward(self, x):
        return DWT_Function.apply(x, self.w_ll, self.w_lh, self.w_hl, self.w_hh)


class IDWT_Function(Function):
    @staticmethod
    def forward(ctx, x, filters):
        ctx.save_for_backward(filters)
        ctx.shape = x.shape

        _, C, _, _ = x.shape
        w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
        x_ll, x_lh, x_hl, x_hh = x[:, :C // 4], x[:, C // 4:C * 2 // 4], x[:, C * 2 // 4:C * 3 // 4], x[:, C * 3 // 4:]
        x_1_ll = torch.nn.functional.conv_transpose2d(x_ll, w_ll.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        x_1_lh = torch.nn.functional.conv_transpose2d(x_lh, w_lh.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        x_1_hl = torch.nn.functional.conv_transpose2d(x_hl, w_hl.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        x_1_hh = torch.nn.functional.conv_transpose2d(x_hh, w_hh.expand(C // 4, -1, -1, -1), stride=2, groups=C // 4)
        return x_1_ll + x_1_lh + x_1_hl + x_1_hh

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            filters = ctx.saved_tensors
            filters = filters[0]
            _, C, _, _ = ctx.shape
            C //= 4

            w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
            x_ll = torch.nn.functional.conv2d(dx, w_ll.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            x_lh = torch.nn.functional.conv2d(dx, w_lh.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            x_hl = torch.nn.functional.conv2d(dx, w_hl.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            x_hh = torch.nn.functional.conv2d(dx, w_hh.unsqueeze(1).expand(C, -1, -1, -1) / 4, stride=2, groups=C)
            dx = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return dx, None


class IDWT_2D(nn.Module):
    def __init__(self):
        super(IDWT_2D, self).__init__()
        w_ll = torch.tensor([[[[1, 1], [1, 1]]]], dtype=torch.float32, requires_grad=False)
        w_lh = torch.tensor([[[[1, 1], [-1, -1]]]], dtype=torch.float32, requires_grad=False)
        w_hl = torch.tensor([[[[1, -1], [1, -1]]]], dtype=torch.float32, requires_grad=False)
        w_hh = torch.tensor([[[[1, -1], [-1, 1]]]], dtype=torch.float32, requires_grad=False)

        filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0)
        self.register_buffer('filters', filters)
        self.filters = filters

    def forward(self, x):
        return IDWT_Function.apply(x, self.filters)


class raise_channel(nn.Module):
    def __init__(self, in_channel, target_channel):
        super(raise_channel, self).__init__()
        self.raise_conv = nn.Sequential(
            nn.Conv2d(in_channel, target_channel, 5, 1, 2, bias=True),
            nn.PReLU(num_parameters=target_channel, init=0.01),
            nn.Conv2d(target_channel, target_channel, 3, 1, 1, bias=True),
        )

    def forward(self, x):
        x = self.raise_conv(x)
        return x


class reduce_channel(nn.Module):
    def __init__(self, ms_target_channel, L_up_channel):
        super(reduce_channel, self).__init__()
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(ms_target_channel, ms_target_channel, 3, 1, 1, bias=True),
            nn.PReLU(num_parameters=ms_target_channel, init=0.01),
            nn.Conv2d(ms_target_channel, L_up_channel, 3, 1, 1, bias=True),
            nn.Conv2d(L_up_channel, L_up_channel, 3, 1, 1, bias=True),
        )

    def forward(self, x):
        return self.reduce_conv(x)


class FFN(nn.Module):
    def __init__(self, in_channel, FFN_channel, out_channel):
        super(FFN, self).__init__()
        self.FFN_channel, self.out_channel = FFN_channel, out_channel
        self.linear_1 = nn.Linear(in_channel, FFN_channel)
        self.conv1 = nn.Conv2d(FFN_channel, FFN_channel, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(FFN_channel, FFN_channel, 1, 1, 0, bias=True)
        self.linear_2 = nn.Linear(FFN_channel, out_channel)
        self.act = nn.PReLU(num_parameters=FFN_channel, init=0.01)

    def forward(self, x):
        B, C, H, W = x.shape
        rs1 = self.linear_1(x.permute(0, 2, 3, 1).reshape(B, -1, C)).permute(0, 2, 1).reshape(B, self.FFN_channel, H, W)
        rs2 = self.act(self.conv1(rs1))
        rs3 = self.conv2(rs2) + rs1
        rs4 = self.linear_2(rs3.permute(0, 2, 3, 1).reshape(B, -1, self.FFN_channel)).permute(0, 2, 1).reshape(B, self.out_channel, H, W)
        return rs4


class FFN_2(nn.Module):
    def __init__(self, in_channel, FFN_channel, out_channel):
        super(FFN_2, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, FFN_channel, 3, 1, 2, bias=True, dilation=2)
        self.conv2 = nn.Conv2d(FFN_channel, FFN_channel, 3, 1, 1, bias=True)
        self.conv3 = nn.Conv2d(FFN_channel, FFN_channel, 1, 1, 0, bias=True)
        self.conv4 = nn.Conv2d(FFN_channel, out_channel, 3, 1, 1, bias=True)
        self.act = nn.PReLU(num_parameters=FFN_channel, init=0.01)

    def forward(self, x):
        rs1 = self.conv1(x)
        rs2 = self.act(self.conv2(rs1))
        rs3 = self.conv3(rs2) + rs1
        rs4 = self.conv4(rs3)
        return rs4


class conv_IDWT(nn.Module):
    def __init__(self, channel):
        super(conv_IDWT, self).__init__()
        self.res_block = resblock(channel=channel)
        self.IDWT = IDWT_2D()

    def forward(self, x):
        rs1 = self.IDWT(x)
        rs2 = self.res_block(rs1)
        return rs2


class resblock(nn.Module):
    def __init__(self, channel):
        super(resblock, self).__init__()
        self.conv1 = nn.Conv2d(channel, channel, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(channel, channel, 3, 1, 1, bias=True)
        self.act = nn.PReLU(num_parameters=channel, init=0.01)

    def forward(self, x):
        rs1 = self.act(self.conv1(x))
        rs2 = self.conv2(rs1) + x
        return rs2
    
class combine(nn.Module):
    def __init__(self, channel):
        super(combine, self).__init__()
        self.resblock = resblock(channel=channel)
        self.a = nn.Parameter(torch.tensor(0.5), requires_grad=True)
        

    def forward(self, x1, x2):
        
        rs1 = self.a * x1 +  (1 - self.a ) * x2
        rs2 = self.resblock(rs1)
        return rs2

class DWC(nn.Module):
    def __init__(self, channel):
        super(DWC, self).__init__()
        self.linear = nn.Linear(channel, channel, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape
        rs1 = self.linear(x.permute(0, 2, 3, 1).reshape(B, -1, C))
        rs2 = self.sigmoid(rs1).permute(0, 2, 1).reshape(B, C, H, W)
        return rs2

         
class IDWT(nn.Module):
    def __init__(self, pan_ll_channel, L_up_channel, head_channel, dropout):
        super(IDWT, self).__init__()
        self.pan_ll_channel = pan_ll_channel
        self.WD = DWT_2D()
        self.v_ll_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_lh_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_hl_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.v_hh_attn = Attention(channel=L_up_channel, head_channel=head_channel, dropout=dropout)
        self.mlp = FFN(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.wd_ll_conv = DWC(channel=pan_ll_channel)
        self.wd_lh_conv = DWC(channel=pan_ll_channel)
        self.wd_hl_conv = DWC(channel=pan_ll_channel)
        self.wd_hh_conv = DWC(channel=pan_ll_channel)
        self.conv_idwt_pan = conv_IDWT(channel=pan_ll_channel)
        self.conv_idwt_up = conv_IDWT(channel=L_up_channel)
        self.combine = combine(channel=L_up_channel)
        self.resblock = resblock(channel=L_up_channel)
        self.resblock_1 = resblock(channel=L_up_channel)
        self.conv_x = FFN_2(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.conv_v = FFN_2(in_channel=L_up_channel, FFN_channel=L_up_channel // 2, out_channel=L_up_channel)
        self.down = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, pan_ll, L_up):
        wd_ll, wd_lh, wd_hl, wd_hh = torch.split(self.WD(pan_ll),
                                                 [self.pan_ll_channel, self.pan_ll_channel, self.pan_ll_channel,
                                                  self.pan_ll_channel], dim=1)

        L_up = self.down(L_up)
        pre_v = self.combine(x1=wd_ll, x2=L_up)
        v = self.resblock(pre_v)

        v_ll = self.v_ll_attn(q=wd_ll, k=wd_ll, v=v)
        v_lh = self.v_lh_attn(q=wd_lh, k=wd_ll, v=v)
        v_hl = self.v_hl_attn(q=wd_hl, k=wd_ll, v=v)
        v_hh = self.v_hh_attn(q=wd_hh, k=wd_ll, v=v)
        v_idwt = self.conv_idwt_up(torch.cat([v_ll, v_lh, v_hl, v_hh], dim=1))

        x_idwt = self.conv_idwt_pan(
            torch.cat([self.wd_ll_conv(wd_ll), self.wd_lh_conv(wd_lh), self.wd_hl_conv(wd_hl), self.wd_hh_conv(wd_hh)],
                      dim=1))
        x_1 = self.conv_x(x_idwt) + self.conv_v(v_idwt)
        x = self.resblock_1(x_1)
        return x
    
def dwt_init(x):

    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    return torch.cat((x_LL, x_HL, x_LH, x_HH), 1),(x_LL,x_HL,x_LH,x_HH)
def iwt_init(x):
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    #print([in_batch, in_channel, in_height, in_width])
    out_batch, out_channel, out_height, out_width = in_batch,int(in_channel/4),r * in_height, r * in_width
    x1 = x[:,0:out_channel, :, :] / 2
    x2 = x[:,out_channel:out_channel * 2, :, :] / 2
    x3 = x[:,out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:,out_channel * 3:out_channel * 4, :, :] / 2
    h = torch.zeros([out_batch, out_channel, out_height,
                     out_width]).float().cuda()

    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4

    return h
class DWT(nn.Module):
    def __init__(self):
        super(DWT,self).__init__()
        self.requires_grad = False
    def forward(self,x):
        return dwt_init(x)
class IWT(nn.Module):
    def __init__(self):
        super(IWT,self).__init__()
        self.requires_grad = False
    def forward(self,x_LL,x_HL,x_LH,x_HH):
        x = torch.cat((x_LL, x_HL, x_LH, x_HH), 1)
        return iwt_init(x)
    
class SA(nn.Module):
    def __init__(self):
        super(SA,self).__init__()
        self.conv = nn.Conv2d(2,1,kernel_size=7,padding=3)
    def forward(self,x):
        avca = torch.mean(x,dim=1,keepdim=True)
        maca = torch.max(x,dim=1,keepdim=True)[0]
        com = torch.cat([maca,avca],dim=1)
        sa = self.conv(com)
        return torch.sigmoid(sa)
class FFU(nn.Module):
    def __init__(self):
        super(FFU,self).__init__()
        self.sa = SA()
    def forward(self,dfm,x):
        wei = self.sa(dfm-x)
        out = x+dfm*wei
        return out
    
class DwtFusion(nn.Module):
    def __init__(self,channels):
        super(DwtFusion, self).__init__()
        self.LL_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.HL_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.LH_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.HH_fuse = nn.Sequential(nn.Conv2d(2*channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.down  = nn.Conv2d(channels,channels,3,2,1)
        self.downms = nn.Conv2d(channels,channels,3,2,1)
        self.conv1 = nn.Conv2d(channels,channels,3,1,1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.fu1 = FFU()
        self.fu2 = FFU()
        self.fu3 = FFU()
        self.dwt = DWT()
        self.idwt = IWT()
    def forward(self,msf,panf):
        _,(pan_LL, pan_HL, pan_LH, pan_HH)=self.dwt(panf)
        _,(ms_LL, ms_HL, ms_LH, ms_HH)=self.dwt(msf)

        ll_fused = self.LL_fuse(torch.cat([ms_LL,pan_LL],1))
        hl_fused = self.HL_fuse(torch.cat([ms_HL, pan_HL], 1))
        lh_fused = self.LH_fuse(torch.cat([ms_LH, pan_LH], 1))
        hh_fused = self.HH_fuse(torch.cat([ms_HH, pan_HH], 1))
        fea = self.down(panf)
        for_c = fea-ll_fused
        hl_fused = self.conv1(self.fu1(for_c,hl_fused))
        lh_fused = self.conv2(self.fu2(for_c,lh_fused))
        hh_fused = self.conv3(self.fu3(for_c,hh_fused))
        fused = self.idwt(self.conv4(self.downms(msf)),hl_fused,lh_fused,hh_fused)
        return msf+fused
    
class FrequencyDomain(nn.Module):
    def __init__(self, channels):
        super(FrequencyDomain, self).__init__()
        self.pre1 = nn.Conv2d(channels, channels, 1, 1, 0)
        self.pre2 = nn.Conv2d(channels, channels, 1, 1, 0)

        self.pha_fuse = nn.Sequential(nn.Conv2d(2*channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                      nn.Conv2d(channels, channels, 1, 1, 0))
        self.amp_IR = nn.Sequential(nn.Conv2d(channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                      nn.Conv2d(channels, channels, 1, 1, 0))
        self.amp_VIS = nn.Sequential(nn.Conv2d(channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                   nn.Conv2d(channels, channels, 1, 1, 0))
        self.pha_IR = nn.Sequential(nn.Conv2d(channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                      nn.Conv2d(channels, channels, 1, 1, 0))
        self.pha_VIS = nn.Sequential(nn.Conv2d(channels, channels, 1, 1, 0), nn.LeakyReLU(0.1, inplace=False),
                                   nn.Conv2d(channels, channels, 1, 1, 0))

        self.post_IR = nn.Conv2d(channels, channels, 3, 1, 1)
        self.post_VIS = nn.Conv2d(channels, channels, 3, 1, 1)

    def forward(self, VIS, IR):
        VIS_in = VIS
        _, _, H, W = VIS.shape

        VIS = torch.fft.rfft2(self.pre1(VIS)+1e-8, norm= 'backward')
        IR = torch.fft.rfft2(self.pre2(IR)+1e-8, norm= 'backward')

        VIS_amp = torch.abs(VIS)
        VIS_pha = torch.angle(VIS)
        IR_amp = torch.abs(IR)
        IR_pha = torch.angle(IR)

        pha_fuse = self.pha_fuse(torch.cat([VIS_pha, IR_pha], 1))
        amp_VIS = self.amp_VIS(VIS_amp)
        amp_IR = self.amp_IR(IR_amp)
        pha_IR = self.pha_IR(IR_pha)
        pha_VIS = self.pha_VIS(VIS_pha)

        real_VIS = amp_VIS * torch.cos(pha_fuse) + 1e-8
        real_VIS_1 = amp_VIS * torch.cos(pha_VIS) + 1e-8
        imag_VIS = amp_VIS * torch.sin(pha_fuse) + 1e-8
        imag_VIS_1 = amp_VIS * torch.sin(pha_VIS) + 1e-8
        real_IR = amp_IR * torch.cos(pha_fuse) + 1e-8
        real_IR_1 = amp_IR * torch.cos(pha_IR) + 1e-8
        imag_IR = amp_IR * torch.sin(pha_fuse) + 1e-8
        imag_IR_1 = amp_IR * torch.sin(pha_IR) + 1e-8

        out_VIS_1 = torch.complex(real_VIS_1, imag_VIS_1) + 1e-8
        out_IR_1 = torch.complex(real_IR_1, imag_IR_1) + 1e-8
        out_VIS = torch.complex(real_VIS, imag_VIS) + 1e-8
        out_IR = torch.complex(real_IR, imag_IR) + 1e-8

        out_VIS = torch.abs(torch.fft.irfft2(out_VIS, s=(H, W), norm='backward'))
        out_IR = torch.abs(torch.fft.irfft2(out_IR, s=(H, W), norm='backward'))
        out_VIS_1 = torch.abs(torch.fft.irfft2(out_VIS_1, s=(H, W), norm='backward'))
        out_IR_1 = torch.abs(torch.fft.irfft2(out_IR_1, s=(H, W), norm='backward'))

        return self.post_VIS(out_VIS+out_VIS_1), self.post_IR(out_IR+out_IR_1)
    
class FourierUnit(nn.Module):
    def __init__(self, dim):
        super(FourierUnit, self).__init__()

        self.conv = nn.Sequential(nn.Conv2d(dim * 2, dim * 2, 1), nn.ReLU(True),
                                  nn.Conv2d(dim * 2, dim * 2, 1))

    def forward(self, x):
        fft_dim = (-2, -1)
        ffted = torch.fft.rfftn(x, dim=fft_dim)
        ffted = torch.cat((ffted.real, ffted.imag), 1)
        ffted = self.conv(ffted)
        real, imag = torch.chunk(ffted, 2, dim=1)
        ffted = torch.complex(real, imag)
        ifft_shape_slice = x.shape[-2:]
        output = torch.fft.irfftn(ffted, s=ifft_shape_slice, dim=fft_dim)
        return output

class Att(nn.Module):
    def __init__(self, dim):
        super(Att, self).__init__()
        self.four = FourierUnit(dim)
        self.conv1 = nn.Conv2d(dim * 2, dim, 1)
        self.conv2 = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.Sigmoid())
        self.gate = Gate(dim)
        self.softmax = nn.Softmax(dim=1)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(dim, dim, 1, bias=True)
        )
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # Pixel Attention
        self.pa = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, padding_mode='reflect', groups=dim, bias=True),
            nn.Conv2d(dim, dim // 8, 1, padding=0),
            nn.ReLU(True),
            nn.Conv2d(dim // 8, dim, 1, padding=0),
            nn.Conv2d(dim, dim, 3, 1, 1, padding_mode='reflect', groups=dim, bias=True),
        )

    def forward(self, x, y):
        res = self.conv1(torch.cat([x, y], 1))
        att1 = self.mlp(self.avg_pool(res)).expand_as(res) + self.mlp(self.max_pool(res)).expand_as(res) + self.pa(res)
        att2 = self.four(res)
        att = self.gate(att2, att1)
        att = self.conv2(att)
        out = att * res
        return out


class ResBlock(nn.Module):
    def __init__(self, dim):
        super(ResBlock, self).__init__()
        self.conv = nn.Sequential(nn.Conv2d(dim, dim, 3, 1, 1, bias=True, padding_mode='reflect'), nn.ReLU(True),
                                  nn.Conv2d(dim, dim, 3, 1, 1, bias=True, padding_mode='reflect'))

    def forward(self, x):
        return self.conv(x) + x


class Gate(nn.Module):
    def __init__(self, dim):
        super(Gate, self).__init__()
        self.conv = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.Sigmoid())

    def forward(self, x, y):
        res = self.conv(x - y) * x + y
        return res


class FFC(nn.Module):
    def __init__(self, dim):
        super(FFC, self).__init__()
        self.ffc2 = FourierUnit(dim)
        self.res2 = ResBlock(dim)
        self.att = Att(dim)
        self.cat = nn.Conv2d(dim * 2, dim, 1)
        self.g1 = Gate(dim)
        self.g2 = Gate(dim)

    def forward(self, x1,x2):
        res1 = self.g1(x2, x1)
        res2 = self.g2(x1, x2)
        res1 = self.res2(res1)
        res2 = self.ffc2(res2)
        out = self.att(res1, res2) 
        return out
    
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
        _,sf = self.spatial(x1, x2)
        ff = self.frequency(x1, x2)
        out = self.ffc(sf, ff)
        return out
    

class FreDiff(nn.Module):
    def __init__(self, channels,rgb_channels):
        super(FreDiff, self).__init__()

        self.fuse_c = nn.Sequential(nn.Conv2d(channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.fuse_sub = nn.Sequential(nn.Conv2d(channels,channels,1,1,0),nn.LeakyReLU(0.1,inplace=False),
                                      nn.Conv2d(channels,channels,1,1,0))
        self.post = nn.Conv2d(2*channels,channels,1,1,0)
        self.pre_rgb = nn.Conv2d(rgb_channels,channels,1,1,0)
        self.pre_dep = nn.Conv2d(channels,channels,1,1,0)

        self.sig = nn.Sigmoid()

    def forward(self, dp, rgb):

        dp1 = self.pre_dep(dp)
        rgb1 = self.pre_rgb(rgb)

        fuse_c = self.fuse_c(dp1)

        fuse_sub = self.fuse_sub(torch.abs(rgb1 - dp1))
        cat_fuse = torch.cat([fuse_c,fuse_sub],1)

        return self.post(cat_fuse)

class SDB(nn.Module):
    def __init__(self, channels,rgb_channels):
        super(SDB, self).__init__()
        self.pre1 = nn.Conv2d(channels,channels,1,1,0)
        self.pre2 = nn.Conv2d(rgb_channels,rgb_channels,1,1,0)
        self.amp_fuse = FreDiff(channels,rgb_channels)
        self.pha_fuse = FreDiff(channels,rgb_channels)
        self.post = nn.Conv2d(channels,channels,1,1,0)

    def forward(self, dp, rgb):
        
        _, _, H, W = dp.shape
        dp = torch.fft.rfft2(self.pre1(dp)+1e-8, norm='backward')
        rgb = torch.fft.rfft2(self.pre2(rgb)+1e-8, norm='backward')
        dp_amp = torch.abs(dp)
        dp_pha = torch.angle(dp)
        rgb_amp = torch.abs(rgb)
        rgb_pha = torch.angle(rgb)
        amp_fuse = self.amp_fuse(dp_amp,rgb_amp)
        pha_fuse = self.pha_fuse(dp_pha,rgb_pha)

        real = amp_fuse * torch.cos(pha_fuse)+1e-8
        imag = amp_fuse * torch.sin(pha_fuse)+1e-8
        out = torch.complex(real, imag)+1e-8
        out = torch.abs(torch.fft.irfft2(out, s=(H, W), norm='backward'))

        return self.post(out)
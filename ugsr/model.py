import torch
import torch.nn as nn
import torch.nn.functional as F
from ugsr.align import AlignedSpatialFrequencyFusionBlock

class DownSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(DownSample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(in_channels, (in_channels+s_factor)//4, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))
    def forward(self, x):
        return self.body(x)

class UpSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(UpSample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(in_channels, (in_channels+s_factor) * 4, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)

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
    def __init__(self, n_feat, kernel_size, act, bias, scale_unetfeats,  cross=True, deformable_groups=8,max_residue_magnitude=10):
        super(Encoder, self).__init__()
        self.encoder_level1 = ResBlock(n_feat, kernel_size, bias=bias, act=act)
        self.encoder_level2 = ResBlock(n_feat + scale_unetfeats, kernel_size, bias=bias, act=act)
        self.encoder_level3 = ResBlock(n_feat + (scale_unetfeats * 2), kernel_size, bias=bias, act=act)
        self.encoder_level11 = ResBlock(n_feat, kernel_size, bias=bias, act=act)
        self.encoder_level21 = ResBlock(n_feat + scale_unetfeats, kernel_size, bias=bias, act=act)
        self.encoder_level31 = ResBlock(n_feat + (scale_unetfeats * 2), kernel_size, bias=bias, act=act)
        self.down12 = DownSample(n_feat, scale_unetfeats)
        self.down23 = DownSample(n_feat + scale_unetfeats, scale_unetfeats)
        self.down12_rgb = DownSample(n_feat, scale_unetfeats)
        self.down23_rgb = DownSample(n_feat + scale_unetfeats, scale_unetfeats)
        if cross:
            self.image_event_transformer1 = AlignedSpatialFrequencyFusionBlock(n_feat, deformable_groups,max_residue_magnitude)#AMoFE(channels=n_feat, num_experts=3, k=3)
            self.image_event_transformer2 = AlignedSpatialFrequencyFusionBlock(n_feat + scale_unetfeats, deformable_groups,max_residue_magnitude)#AMoFE(channels=n_feat + scale_unetfeats, num_experts=3, k=3)
            self.image_event_transformer3 = AlignedSpatialFrequencyFusionBlock(n_feat + 2 * scale_unetfeats, deformable_groups,max_residue_magnitude)#AMoFE(channels=n_feat + 2 * scale_unetfeats, num_experts=3, k=3)

    def forward(self, x,rgb):
        enc1 = self.encoder_level1(x)
        enc_rgb1=self.encoder_level11(rgb)
        enc1,_ = self.image_event_transformer1(enc1, enc_rgb1)
        

        x = self.down12(enc1)
        rgb2=self.down12_rgb(enc_rgb1)

        enc2 = self.encoder_level2(x)
        enc_rgb2=self.encoder_level21(rgb2)
        enc2,_ = self.image_event_transformer2(enc2, enc_rgb2)

        x = self.down23(enc2)
        rgb3=self.down23_rgb(enc_rgb2)

        enc3 = self.encoder_level3(x)
        enc_rgb3=self.encoder_level31(rgb3)
        enc3,_ = self.image_event_transformer3(enc3, enc_rgb3)

        return [enc1, enc2, enc3]

class SkipUpSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(SkipUpSample, self).__init__()
        self.up = nn.Sequential(nn.Conv2d(in_channels+s_factor, in_channels*4, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))
    def forward(self, x, y):
        x = self.up(x)
        x = x + y
        return x

class Decoder(nn.Module):
    def __init__(self, n_feat, kernel_size, act, bias, scale_unetfeats):
        super(Decoder, self).__init__()

        self.decoder_level1 = ResBlock(n_feat, kernel_size, bias=bias, act=act)
        self.decoder_level2 = ResBlock(n_feat + scale_unetfeats, kernel_size, bias=bias, act=act)
        self.decoder_level3 = ResBlock(n_feat + 2 * scale_unetfeats, kernel_size, bias=bias, act=act)

        self.skip_attn1 = conv(n_feat, n_feat, kernel_size, bias=bias)
        self.skip_attn2 = conv(n_feat + scale_unetfeats, n_feat + scale_unetfeats, kernel_size, bias=bias)

        self.up21 = SkipUpSample(n_feat, scale_unetfeats)
        self.up32 = SkipUpSample(n_feat + scale_unetfeats, scale_unetfeats)

    def forward(self, outs):
        enc1, enc2, enc3 = outs
        dec3 = self.decoder_level3(enc3)

        x = self.up32(dec3, self.skip_attn2(enc2))
        dec2 = self.decoder_level2(x)

        x = self.up21(dec2, self.skip_attn1(enc1))
        dec1 = self.decoder_level1(x)

        return [dec1, dec2, dec3]


class UGIR(nn.Module):
    def __init__(self, scale_factor=8, n_feat=64, scale_unetfeats=32, kernel_size=3, bias=True):
        super(UGIR, self).__init__()

        act = nn.PReLU()
        self.scale_factor = scale_factor

        self.shallow_ir = conv(1, n_feat, kernel_size, bias=bias)
        self.shallow_rgb = conv(3, n_feat, kernel_size, bias=bias)
        self.thermal_encoder = Encoder(n_feat, kernel_size, act, bias, scale_unetfeats, cross=True)
        self.thermal_decoder = Decoder(n_feat, kernel_size, act, bias, scale_unetfeats)
        self.tail = conv(n_feat, 1, kernel_size, bias=bias)
    def forward(self, in_thermal, rgb):
        in_thermal = F.interpolate(in_thermal, scale_factor=self.scale_factor, mode='bicubic')
        x = self.shallow_ir(in_thermal)
        rgb = self.shallow_rgb(rgb)
        feat2 = self.thermal_encoder(x, rgb)
        res2 = self.thermal_decoder(feat2)
        out = self.tail(res2[0]) + in_thermal
        return out
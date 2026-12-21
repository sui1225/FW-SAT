import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse
import math

# -------------------------
# Utilities: DWT / IWT helper
# -------------------------
class SingleLevelWavelet:
    """Single-level DWT / IWT wrapper using pytorch_wavelets (J=1)."""
    def __init__(self, wave='haar', mode='zero'):
        self.dwt = DWTForward(J=1, wave=wave, mode=mode)
        self.iwt = DWTInverse(wave=wave, mode=mode)


    def dwt_once(self, x):
        self.dwt = self.dwt.to(x.device)
        LL, HF = self.dwt(x)   # HF is list length 1

        # HF[0] shape = (B, C, 3, H/2, W/2)
        high = HF[0]
        B, C, _, H, W = high.shape

        LH = high[:, :, 0, :, :]
        HL = high[:, :, 1, :, :]
        HH = high[:, :, 2, :, :]

        HF_cat = torch.cat([LH, HL, HH], dim=1)  # (B, 3C, H, W)
        return LL, HF_cat

    def iwt_once(self, LL, HF_cat):
        # HF_cat: (B, 3C, H, W) => split into (LH,HL,HH)
        self.iwt = self.iwt.to(LL.device)
        B, C3, H, W = HF_cat.shape
        assert C3 % 3 == 0
        LH, HL, HH = torch.chunk(HF_cat, 3, dim=1) 
        
        LH, HL, HH = LH.unsqueeze(2), HL.unsqueeze(2), HH.unsqueeze(2)
        HF_5D = torch.cat([LH, HL, HH], dim=2)
        
    
        HF = [HF_5D] 
      
        recon = self.iwt((LL, HF)) 
        return recon

class FAAttention(nn.Module):
 
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.scale = math.sqrt(dim)
        self.q_ll = nn.Linear(dim, dim, bias=False)
        self.k_ll = nn.Linear(dim, dim, bias=False)
        self.v_ll = nn.Linear(dim, dim, bias=False)

        self.compress_hf = nn.Conv2d(3 * dim, dim, kernel_size=1, bias=False)
        self.q_h = nn.Linear(dim, dim, bias=False)
        self.k_h = nn.Linear(dim, dim, bias=False)

        self.out_proj = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)

    def flatten_spatial(self, x):
    
        B, C, H, W = x.shape
        n = H * W
        return x.view(B, C, n).permute(0, 2, 1).contiguous()  # (B, N, C)

    def forward(self, lf_ir, lf_rgb, hf_ir=None, hf_rgb=None):
       
        B, C, h, w = lf_ir.shape
        N = h * w

        # Flatten spatial
        qLL = self.flatten_spatial(lf_ir)    # (B, N, C)
        kLL = self.flatten_spatial(lf_rgb)
        vLL = self.flatten_spatial(lf_rgb)

        # Linear proj
        qLLp = self.q_ll(qLL)   # (B, N, C)
        kLLp = self.k_ll(kLL)
        vLLp = self.v_ll(vLL)

        attn_L = torch.matmul(qLLp, kLLp.transpose(-2, -1)) / self.scale
        attn_L = torch.softmax(attn_L, dim=-1)  # along key positions

        # Aggregate values
        out_L = torch.matmul(attn_L, vLLp)  # (B, N, C)
        if hf_rgb is not None:
            hf_rgb_c = self.compress_hf(hf_rgb)  # (B, C, h, w)
            qH = self.q_h(self.flatten_spatial(lf_ir))   # (B, N, C)
            kH = self.k_h(self.flatten_spatial(hf_rgb_c))# (B, N, C)
            attn_H = torch.matmul(qH, kH.transpose(-2, -1)) / self.scale  # (B, N, N)
            attn_H = torch.softmax(attn_H, dim=-1)
            attn_H_scalar = attn_H.mean(dim=-1, keepdim=True)  # (B, N, 1)
        else:
            attn_H_scalar = torch.zeros((B, N, 1), device=lf_ir.device)

        # combine: out = out_L * (1 + attn_H_scalar)
        out = out_L * (1.0 + attn_H_scalar)

        out = self.ln(out)
        out = self.out_proj(out)  # (B, N, C)
        out = out.permute(0, 2, 1).contiguous().view(B, C, h, w)
        return out

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)
# -------------------------
class WaveletUNetFA(nn.Module):
    def __init__(self, in_ch_ir=1, in_ch_rgb=3, base_ch=64, levels=3, wave='haar'):
        
        super().__init__()
        assert levels >= 1
        self.levels = levels
        self.base_ch = base_ch

        self.ir_enc0 = ConvBlock(in_ch_ir, base_ch)
        self.rgb_enc0 = ConvBlock(in_ch_rgb, base_ch)
        self.wav = SingleLevelWavelet(wave=wave)
        self.ir_enc_levels = nn.ModuleList()
        self.rgb_enc_levels = nn.ModuleList()
        for l in range(levels):
            self.ir_enc_levels.append(ConvBlock(base_ch, base_ch))
            self.rgb_enc_levels.append(ConvBlock(base_ch, base_ch))

        self.bottleneck_conv_ir = ConvBlock(base_ch, base_ch)
        self.bottleneck_conv_rgb = ConvBlock(base_ch, base_ch)
        self.fa = FAAttention(dim=base_ch)
        self.dec_convs = nn.ModuleList()
        for l in range(levels):
            self.dec_convs.append(ConvBlock(base_ch, base_ch))

        self.final_conv = nn.Conv2d(base_ch, in_ch_ir, kernel_size=1)

        self.rgb_hf_proc = nn.ModuleList([nn.Conv2d(3*base_ch, 3*base_ch, kernel_size=3, padding=1) for _ in range(levels)])

    def forward(self, ir, rgb):
       
        B, _, H, W = ir.shape
     
        ir_feat = self.ir_enc0(ir)     # (B, C, H, W)
        rgb_feat = self.rgb_enc0(rgb)  # (B, C, H, W)

       
        lf_ir = ir_feat
        lf_rgb = rgb_feat
        lf_skips_ir = []    # keep LF skips for decoder
        hf_skips_rgb = []   # keep HF from RGB for decoder (we'll use RGB HF to inject details)
        for level in range(self.levels):
            lf_skips_ir.append(lf_ir)   # will be used in decoder (from shallow to deep order)
            LL_ir, HF_ir = self.wav.dwt_once(lf_ir)    # LL_ir: (B,C,h/2,w/2), HF_ir: (B,3C,h/2,w/2)
            LL_rgb, HF_rgb = self.wav.dwt_once(lf_rgb)
            

          
            LL_ir = self.ir_enc_levels[level](LL_ir)
            LL_rgb = self.rgb_enc_levels[level](LL_rgb)
  
            #lf_skips_ir.append(LL_ir)    # will be used in decoder (from shallow to deep order)
            hf_skips_rgb.append(self.rgb_hf_proc[level](HF_rgb))  # processed HF_rgb (B,3C,h/2,w/2)

           
            lf_ir = LL_ir
            lf_rgb = LL_rgb

        
        bott_ir = self.bottleneck_conv_ir(lf_ir)   # deepest LF IR (B,C,h,w)
        bott_rgb = self.bottleneck_conv_rgb(lf_rgb) # deepest LF RGB

      
        hf_bott_rgb = hf_skips_rgb[-1] if len(hf_skips_rgb) > 0 else None

       
        enhanced_bott_ir = self.fa(bott_ir, bott_rgb, hf_ir=None, hf_rgb=hf_bott_rgb)  # (B,C,h,w)

      
        cur_lf = enhanced_bott_ir
        for level in reversed(range(self.levels)):
           
            hf_rgb_level = hf_skips_rgb[level]
          
            recon = self.wav.iwt_once(cur_lf, hf_rgb_level)  # (B, C, H*2, W*2)
           
            skip_lf = lf_skips_ir[level]
           
            if recon.shape != skip_lf.shape:
               
                recon = F.interpolate(recon, size=skip_lf.shape[2:], mode='bilinear', align_corners=False)
           
            comb = recon + skip_lf
            
           
            cur_lf = self.dec_convs[level](comb)
            
        
        out_ir = self.final_conv(cur_lf)
       
        out_ir = out_ir + ir  # residual connection (keeps thermal baseline)
        return out_ir
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WaveletUNetFA(in_ch_ir=1, in_ch_rgb=3, base_ch=32, levels=3, wave='haar').to(device)
    ir = torch.randn(2, 1, 256, 256).to(device)
    rgb = torch.randn(2, 3, 256, 256).to(device)
    with torch.no_grad():
        out = model(ir, rgb)
    print("in IR shape:", ir.shape, " out IR shape:", out.shape)
"""Network definitions for GRAFT.

Two modules are used, and each of the four stages owns one instance of each.

ConditionNet
    A plain U-Net over the PPG window. It returns the six encoder feature maps
    and the five decoder feature maps; these are the conditioning signal, not
    a prediction.

DiffusionUNetCrossAttention
    The denoiser. A six-level 1-D U-Net over the noisy ECG window, 64 -> 1024
    channels. At every encoder and decoder level the features cross-attend to
    the ConditionNet map of matching width, so the PPG conditions the signal at
    every resolution rather than only at the bottleneck. Encoder levels 2-6
    additionally apply self-attention right after the cross-attention, for
    dependencies inside the ECG itself. The diffusion timestep enters as a
    sinusoidal positional encoding added at each level.

    `use_cross_stage` adds one further cross-attention at the bottleneck, which
    attends to the bottleneck features of the preceding stage. Stages 2 and 4
    use it to read what stages 1 and 3 produced; this is the link that makes
    the four stages a cascade rather than four independent denoisers.

    `use_checkpoint` trades compute for memory with gradient checkpointing;
    it is active during training only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


class SelfAttention(nn.Module):
    def __init__(self, h_size, num_heads=8):
        super().__init__()
        self.mha = nn.MultiheadAttention(h_size, num_heads, batch_first=True)
        self.ln = nn.LayerNorm([h_size])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([h_size]),
            nn.Linear(h_size, h_size),
            nn.GELU(),
            nn.Linear(h_size, h_size),
        )

    def forward(self, x):
        x_ln = self.ln(x)
        attn_out, _ = self.mha(x_ln, x_ln, x_ln)
        attn_out = attn_out + x
        attn_out = self.ff_self(attn_out) + attn_out
        return attn_out


class SAWrapper(nn.Module):
    """(B, C, T) -> self-attention -> (B, C, T)"""
    def __init__(self, h_size, num_heads=8):
        super().__init__()
        self.sa = SelfAttention(h_size, num_heads)

    def forward(self, x):
        x = self.sa(x.permute(0, 2, 1))   # (B, C, T) -> (B, T, C)
        return x.permute(0, 2, 1)          # (B, T, C) -> (B, C, T)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.GELU(),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, x):
        if self.residual:
            return F.gelu(x + self.double_conv(x))
        else:
            return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=False):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="linear", align_corners=True)
            self.conv = DoubleConv(in_channels, in_channels, residual=True)
            self.conv2 = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose1d(in_channels, in_channels, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels * 2, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln_x = nn.LayerNorm([embed_dim])
        self.ln_c = nn.LayerNorm([embed_dim])
        self.ff_cross = nn.Sequential(
            nn.LayerNorm([embed_dim]),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x, c):
        x_t  = x.permute(0, 2, 1)
        x_ln = self.ln_x(x_t)
        c_ln = self.ln_c(c.permute(0, 2, 1))
        attn_out, _ = self.cross_attention(x_ln, c_ln, c_ln)
        attn_out = attn_out + x_t
        attn_out = self.ff_cross(attn_out) + attn_out
        return attn_out.permute(0, 2, 1)


class DiffusionUNetCrossAttention(nn.Module):
    def __init__(self, channels, num_heads=8, use_cross_stage=False, use_checkpoint=False):
        super().__init__()
        self.channels = channels
        self.use_cross_stage = use_cross_stage
        self.use_checkpoint = use_checkpoint

        self.inc_x = DoubleConv(channels, 64)

        self.down1_x = Down(64, 128)
        self.down2_x = Down(128, 256)
        self.down3_x = Down(256, 512)
        self.down4_x = Down(512, 1024)
        self.down5_x = Down(1024, 2048 // 2)

        self.up1_x = Up(1024, 512)
        self.up2_x = Up(512, 256)
        self.up3_x = Up(256, 128)
        self.up4_x = Up(128, 64)
        self.up5_x = Up(64, 32)

        # Cross-attention: the ECG features attend to the PPG condition at
        # every level, one block per channel width.
        self.cross_attention_down1 = CrossAttentionBlock(64,   num_heads)
        self.cross_attention_down2 = CrossAttentionBlock(128,  num_heads)
        self.cross_attention_down3 = CrossAttentionBlock(256,  num_heads)
        self.cross_attention_down4 = CrossAttentionBlock(512,  num_heads)
        self.cross_attention_down5 = CrossAttentionBlock(1024, num_heads)
        self.cross_attention_down6 = CrossAttentionBlock(1024, num_heads)

        self.cross_attention_up1 = CrossAttentionBlock(512,  num_heads)
        self.cross_attention_up2 = CrossAttentionBlock(256,  num_heads)
        self.cross_attention_up3 = CrossAttentionBlock(128,  num_heads)
        self.cross_attention_up4 = CrossAttentionBlock(64,   num_heads)
        self.cross_attention_up5 = CrossAttentionBlock(32,   num_heads)

        # Self-attention: dependencies inside the ECG itself, applied at each
        # encoder level immediately after the cross-attention.
        self.sa1_x = SAWrapper(128,  num_heads)
        self.sa2_x = SAWrapper(256,  num_heads)
        self.sa3_x = SAWrapper(512,  num_heads)
        self.sa4_x = SAWrapper(1024, num_heads)
        self.sa5_x = SAWrapper(1024, num_heads)

        if use_cross_stage:
            self.cross_stage_attn = CrossAttentionBlock(1024, num_heads)

        self.outc_x = OutConv(32, channels)

    def pos_encoding(self, t, channels, embed_size):
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, channels, 2, device=t.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc.view(-1, channels, 1).repeat(1, 1, embed_size)

    def forward(self, x, c, t, verbose=False, cross_features=None, return_features=False):
        t = t.unsqueeze(-1)
        _ckpt = self.use_checkpoint and self.training

        # ---- Encoder ----------------------------------------------------
        x1 = self.inc_x(x)
        x1 = self.cross_attention_down1(x1, c["down_conditions"][0])
        if verbose: print("x1:", x1.shape)

        def _d2(inp):
            out = self.down1_x(inp) + self.pos_encoding(t, 128, inp.shape[-1] // 2)
            out = self.cross_attention_down2(out, c["down_conditions"][1])
            return self.sa1_x(out)
        x2 = grad_ckpt(_d2, x1, use_reentrant=False) if _ckpt else _d2(x1)
        if verbose: print("x2:", x2.shape)

        def _d3(inp):
            out = self.down2_x(inp) + self.pos_encoding(t, 256, x1.shape[-1] // 4)
            out = self.cross_attention_down3(out, c["down_conditions"][2])
            return self.sa2_x(out)
        x3 = grad_ckpt(_d3, x2, use_reentrant=False) if _ckpt else _d3(x2)
        if verbose: print("x3:", x3.shape)

        def _d4(inp):
            out = self.down3_x(inp) + self.pos_encoding(t, 512, x1.shape[-1] // 8)
            out = self.cross_attention_down4(out, c["down_conditions"][3])
            return self.sa3_x(out)
        x4 = grad_ckpt(_d4, x3, use_reentrant=False) if _ckpt else _d4(x3)
        if verbose: print("x4:", x4.shape)

        def _d5(inp):
            out = self.down4_x(inp) + self.pos_encoding(t, 1024, x1.shape[-1] // 16)
            out = self.cross_attention_down5(out, c["down_conditions"][4])
            return self.sa4_x(out)
        x5 = grad_ckpt(_d5, x4, use_reentrant=False) if _ckpt else _d5(x4)
        if verbose: print("x5:", x5.shape)

        def _d6(inp):
            out = self.down5_x(inp) + self.pos_encoding(t, 1024, x1.shape[-1] // 32)
            out = self.cross_attention_down6(out, c["down_conditions"][5])
            out = self.sa5_x(out)
            if self.use_cross_stage and cross_features is not None:
                out = self.cross_stage_attn(out, cross_features['x6'])
            return out
        x6 = grad_ckpt(_d6, x5, use_reentrant=False) if _ckpt else _d6(x5)
        if verbose: print("x6:", x6.shape)

        # ---- Decoder ----------------------------------------------------
        def _u1(inp, skip):
            out = self.up1_x(inp, skip) + self.pos_encoding(t, 512, x1.shape[-1] // 16)
            return self.cross_attention_up1(out, c["up_conditions"][0])
        xu = grad_ckpt(_u1, x6, x5, use_reentrant=False) if _ckpt else _u1(x6, x5)

        def _u2(inp, skip):
            out = self.up2_x(inp, skip) + self.pos_encoding(t, 256, x1.shape[-1] // 8)
            return self.cross_attention_up2(out, c["up_conditions"][1])
        xu = grad_ckpt(_u2, xu, x4, use_reentrant=False) if _ckpt else _u2(xu, x4)

        def _u3(inp, skip):
            out = self.up3_x(inp, skip) + self.pos_encoding(t, 128, x1.shape[-1] // 4)
            return self.cross_attention_up3(out, c["up_conditions"][2])
        xu = grad_ckpt(_u3, xu, x3, use_reentrant=False) if _ckpt else _u3(xu, x3)

        def _u4(inp, skip):
            out = self.up4_x(inp, skip) + self.pos_encoding(t, 64, x1.shape[-1] // 2)
            return self.cross_attention_up4(out, c["up_conditions"][3])
        xu = grad_ckpt(_u4, xu, x2, use_reentrant=False) if _ckpt else _u4(xu, x2)

        def _u5(inp, skip):
            out = self.up5_x(inp, skip) + self.pos_encoding(t, 32, x1.shape[-1])
            return self.cross_attention_up5(out, c["up_conditions"][4])
        xu = grad_ckpt(_u5, xu, x1, use_reentrant=False) if _ckpt else _u5(xu, x1)

        output = self.outc_x(xu)
        output = output.view(-1, self.channels, output.shape[-1])

        if return_features:
            return output, {'x6': x6}
        return output


class ConditionNet(nn.Module):
    """U-Net over the PPG window; returns its feature maps as the condition."""
    def __init__(self, in_channels=1, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        self.inc_c = DoubleConv(in_channels, 64)

        self.down1_c = Down(64, 128)
        self.down2_c = Down(128, 256)
        self.down3_c = Down(256, 512)
        self.down4_c = Down(512, 1024)
        self.down5_c = Down(1024, 2048 // 2)

        self.up1_c = Up(1024, 512)
        self.up2_c = Up(512, 256)
        self.up3_c = Up(256, 128)
        self.up4_c = Up(128, 64)
        self.up5_c = Up(64, 32)

    def forward(self, x, verbose=False):
        _ckpt = self.use_checkpoint and self.training

        d1 = self.inc_c(x)
        d2 = grad_ckpt(self.down1_c, d1, use_reentrant=False) if _ckpt else self.down1_c(d1)
        d3 = grad_ckpt(self.down2_c, d2, use_reentrant=False) if _ckpt else self.down2_c(d2)
        d4 = grad_ckpt(self.down3_c, d3, use_reentrant=False) if _ckpt else self.down3_c(d3)
        d5 = grad_ckpt(self.down4_c, d4, use_reentrant=False) if _ckpt else self.down4_c(d4)
        d6 = grad_ckpt(self.down5_c, d5, use_reentrant=False) if _ckpt else self.down5_c(d5)

        if verbose:
            for i, d in enumerate([d1,d2,d3,d4,d5,d6], 1):
                print(f"d{i}:", d.shape)

        u1 = grad_ckpt(self.up1_c, d6, d5, use_reentrant=False) if _ckpt else self.up1_c(d6, d5)
        u2 = grad_ckpt(self.up2_c, u1, d4, use_reentrant=False) if _ckpt else self.up2_c(u1, d4)
        u3 = grad_ckpt(self.up3_c, u2, d3, use_reentrant=False) if _ckpt else self.up3_c(u2, d3)
        u4 = grad_ckpt(self.up4_c, u3, d2, use_reentrant=False) if _ckpt else self.up4_c(u3, d2)
        u5 = grad_ckpt(self.up5_c, u4, d1, use_reentrant=False) if _ckpt else self.up5_c(u4, d1)

        if verbose:
            for i, u in enumerate([u1,u2,u3,u4,u5], 1):
                print(f"u{i}:", u.shape)

        return {
            "down_conditions": [d1, d2, d3, d4, d5, d6],
            "up_conditions":   [u1, u2, u3, u4, u5],
        }


if __name__ == "__main__":
    device = "cuda:0"

    x  = torch.randn(2, 1, 512).to(device)
    c  = torch.randn(2, 1, 512).to(device)
    ts = torch.randint(0, 100, [2]).to(device)

    cond_net = ConditionNet(in_channels=1).to(device)
    conditions = cond_net(c, verbose=True)

    model = DiffusionUNetCrossAttention(channels=1, num_heads=8).to(device)
    out = model(x, conditions, ts, verbose=True)
    print("output:", out.shape)

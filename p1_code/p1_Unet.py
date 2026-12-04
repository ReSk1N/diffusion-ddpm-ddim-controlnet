import torch
from torch import nn
import math
from typing import Optional


# ==============================================================
# --- 1. Sinusoidal time embeddings ---
# ==============================================================
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor):
        device = timesteps.device
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=device) / (half - 1))
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(len(timesteps), 1, device=device)], dim=-1)
        return emb


# ==============================================================
# --- 2. Attention Block (spatial self-attention) ---
# ==============================================================
class AttentionBlock(nn.Module):
    """
    Multi-head self-attention over spatial positions.
    Input: (B, C, H, W)
    """
    def __init__(self, channels, num_heads=4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)  # each (B, C, H, W)

        # reshape for multi-head: (B, heads, C_head, HW)
        ch = C // self.num_heads
        q = q.reshape(B, self.num_heads, ch, H * W)
        k = k.reshape(B, self.num_heads, ch, H * W)
        v = v.reshape(B, self.num_heads, ch, H * W)

        attn = torch.einsum("bhct,bhcs->bhts", q, k) / math.sqrt(ch)
        attn = torch.softmax(attn, dim=-1)

        out = torch.einsum("bhts,bhcs->bhct", attn, v)
        out = out.reshape(B, C, H, W)
        out = self.proj(out)
        return x + out  # residual


# ==============================================================
# --- 3. ConvBlock with time/cond injection ---
# ==============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim):
        """
        cond_dim: dimensionality of the conditioning vector injected into the block
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch)
        self.cond_proj = nn.Linear(cond_dim, out_ch)

    def forward(self, x, cond):
        """
        x: (B, in_ch, H, W)
        cond: (B, cond_dim)
        """
        h = self.conv1(x)
        h = self.gn1(h)
        h = self.act(h)

        cond_feat = self.cond_proj(cond)[:, :, None, None]
        h = h + cond_feat

        h = self.conv2(h)
        h = self.gn2(h)
        h = self.act(h)
        return h


# ==============================================================
# --- 4. Down / Up blocks with optional attention ---
# ==============================================================
class Down(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, use_attn=False):
        super().__init__()
        self.block = ConvBlock(in_ch, out_ch, cond_dim)
        self.attn = AttentionBlock(out_ch) if use_attn else nn.Identity()
        self.down = nn.Conv2d(out_ch, out_ch, 4, 2, 1)  # halves spatial dims

    def forward(self, x, cond):
        skip = self.block(x, cond)
        skip = self.attn(skip)
        out = self.down(skip)
        return out, skip


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, cond_dim, use_attn=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1)
        self.block = ConvBlock(out_ch + skip_ch, out_ch, cond_dim)
        self.attn = AttentionBlock(out_ch) if use_attn else nn.Identity()

    def forward(self, x, skip, cond):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)
        x = self.block(x, cond)
        x = self.attn(x)
        return x


# ==============================================================
# --- 5. UNet with class + domain conditioning and CFG support ---
# ==============================================================
class UNet(nn.Module):
    def __init__(
        self,
        img_ch: int = 3,
        base_ch: int = 128,
        tdim: int = 256,
        num_classes: int = 11,
        use_domain: bool = True,
        cls_emb_dim: int = 128,
        dom_emb_dim: int = 16,
    ):
        """
        Args:
            num_classes: If you want CFG, pass 11 (0..9 + 10 as unconditional).
                         If you don't want CFG, pass 10 (0..9).
            use_domain: whether to use domain embedding (2 domains: MNIST vs SVHN)
            cls_emb_dim / dom_emb_dim: sizes of the embeddings (you can change)
            tdim: dimension of time embedding (sinusoidal -> MLP)
        """
        super().__init__()

        self.num_classes = num_classes
        # if user included unconditional id in num_classes, set uncond_id to last index
        self.uncond_id = (num_classes - 1) if num_classes > 10 else None
        self.use_domain = use_domain

        # embeddings
        self.cls_emb = nn.Embedding(num_classes, cls_emb_dim)
        cond_dim = cls_emb_dim

        if use_domain:
            self.dom_emb = nn.Embedding(2, dom_emb_dim)
            cond_dim += dom_emb_dim
        else:
            dom_emb_dim = 0

        # time embedding pipeline: sinusoidal -> MLP to tdim
        self.time_sin = SinusoidalPositionEmbeddings(tdim)
        self.time_mlp = nn.Sequential(
            nn.Linear(tdim, tdim * 2),
            nn.SiLU(),
            nn.Linear(tdim * 2, tdim),
        )

        # final conditioning projection: concat(time || cls || dom) -> cond_proj_dim
        # We'll project concatenated vector to a single cond vector used by ConvBlocks:
        self.cond_proj = nn.Linear(tdim + cond_dim, tdim)  # cond vector has size tdim

        # U-Net structure for 28x28 images: 28 -> 14 -> 7 -> 14 -> 28
        self.in_conv = nn.Conv2d(img_ch, base_ch, 3, padding=1)

        # choose where to put attention: mid (14x14) and bottleneck
        self.down1 = Down(base_ch, base_ch, tdim, use_attn=True)            # 28 -> 14
        self.down2 = Down(base_ch, base_ch * 2, tdim, use_attn=False)       # 14 -> 7

        self.bot1 = ConvBlock(base_ch * 2, base_ch * 4, tdim)
        self.bot_attn = AttentionBlock(base_ch * 4)
        self.bot2 = ConvBlock(base_ch * 4, base_ch * 2, tdim)

        self.up2 = Up(base_ch * 2, base_ch * 2, base_ch * 2, tdim, use_attn=False)  # 7 -> 14
        self.up1 = Up(base_ch * 2, base_ch, base_ch, tdim, use_attn=True)           # 14 -> 28

        self.out_conv = nn.Conv2d(base_ch, img_ch, 3, padding=1)
        # keep zero init for diffusion training; for quick sanity tests, you can remove these two lines
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor,
                y: Optional[torch.Tensor] = None, domain: Optional[torch.Tensor] = None):
        """
        x: (B, 3, 28, 28)
        timesteps: (B,) long/integer tensor
        y: (B,) long class labels in [0, num_classes-1] OR -1 to indicate unconditional (if model was constructed with an uncond id)
           You may also pass y=None (interpreted as unconditional if model was created with an uncond id).
        domain: (B,) long domain ids -> 0 (MNIST-like) or 1 (SVHN-like). If self.use_domain==False, ignore.
        """
        B, _, _, _ = x.shape
        device = x.device

        # -------------------------
        # time embedding
        # -------------------------
        # produce a tdim-dim vector per sample
        t_sin = self.time_sin(timesteps)           # dims = tdim (SinusoidalPositionEmbeddings returns appropriate size)
        t_emb = self.time_mlp(t_sin)               # (B, tdim)

        # -------------------------
        # class embedding (with CFG mapping)
        # -------------------------
        if y is None:
            if self.uncond_id is None:
                raise ValueError("y is None but model was built without unconditional id. Set num_classes=11 to enable CFG.")
            y_ids = torch.full((B,), self.uncond_id, dtype=torch.long, device=device)
        else:
            # allow user to pass -1 as unconditional sentinel
            y_in = y.clone()
            if self.uncond_id is not None:
                y_in = torch.where(y_in == -1, torch.full_like(y_in, self.uncond_id), y_in)
            else:
                if (y_in == -1).any():
                    raise ValueError("y contains -1 but model was built without unconditional id. Use num_classes=11 to enable CFG.")
            y_ids = y_in.to(torch.long).to(device)

        c_emb = self.cls_emb(y_ids)  # (B, cls_emb_dim)

        # -------------------------
        # domain embedding
        # -------------------------
        if self.use_domain:
            if domain is None:
                raise ValueError("Model expects domain ids but domain is None. Provide domain tensor with values 0 or 1.")
            d_ids = domain.to(torch.long).to(device)
            d_emb = self.dom_emb(d_ids)  # (B, dom_emb_dim)
            cond_cat = torch.cat([t_emb, c_emb, d_emb], dim=1)
        else:
            cond_cat = torch.cat([t_emb, c_emb], dim=1)

        # -------------------------
        # project conditioning to cond vector used by conv blocks
        # -------------------------
        cond = self.cond_proj(cond_cat)  # (B, tdim)

        # -------------------------
        # forward U-Net
        # -------------------------
        x = self.in_conv(x)

        d1_out, d1_skip = self.down1(x, cond)
        d2_out, d2_skip = self.down2(d1_out, cond)

        b = self.bot1(d2_out, cond)
        b = self.bot_attn(b)
        b = self.bot2(b, cond)

        u2 = self.up2(b, d2_skip, cond)
        u1 = self.up1(u2, d1_skip, cond)

        out = self.out_conv(u1)
        return out


# ==============================================================
# --- 6. Quick test ---
# ==============================================================
if __name__ == "__main__":
    # Example: enable CFG by using num_classes=11 (0..9 + 10 as unconditional id),
    # and use domain handling (2 domains: MNIST=0, SVHN=1)
    model = UNet(img_ch=3, base_ch=64, tdim=256, num_classes=11, use_domain=True)

    x = torch.randn(4, 3, 28, 28)
    t = torch.randint(0, 1000, (4,))
    # labels: 0..9, use -1 to request unconditional (will be mapped to uncond id)
    y = torch.tensor([0, 1, -1, 3])
    # domain ids: 0 = MNIST-like, 1 = SVHN-like
    domain = torch.tensor([0, 1, 1, 0])

    out = model(x, t, y=y, domain=domain)
    print("Output shape:", out.shape)
    print("Num params:", sum(p.numel() for p in model.parameters()))

import math

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from .reconstruction import DGASU_v5


def _drop_path(x, drop_prob, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return _drop_path(x, self.drop_prob, self.training)


class FeatureLayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-06):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


def _make_groups(channels, group_width):
    preferred = max(1, channels // group_width)
    g = math.gcd(channels, preferred)
    return max(1, g)


class LocalAggregationBlock(nn.Module):
    def __init__(self, dim, mlp_ratio, group_width):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        groups = _make_groups(hidden, group_width)
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=groups),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class GatedEnhancedFFNLite(nn.Module):
    def __init__(self, dim, mlp_ratio, drop, group_width):
        super().__init__()
        hidden = max(dim, int(dim * mlp_ratio))
        hidden = hidden + hidden % 2
        self.hidden = hidden
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        branch_dim = hidden // 2
        groups = _make_groups(branch_dim, group_width)
        self.branch = nn.Sequential(
            nn.Conv2d(branch_dim, branch_dim, 1),
            nn.Conv2d(branch_dim, branch_dim, 3, 1, 1, groups=groups),
        )
        self.gate = nn.Sequential(nn.Conv2d(branch_dim, branch_dim, 1), nn.Sigmoid())
        self.drop2 = nn.Dropout(drop)
        self.fc2 = nn.Conv2d(branch_dim, dim, 1)
        self.skip = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x_main, x_gate = torch.chunk(x, 2, dim=1)
        x_main = self.branch(x_main)
        x = x_main * self.gate(x_gate)
        x = self.drop2(x)
        x = self.fc2(x)
        return self.skip(residual) + x


class CrossScaleOverlapFusionLite(nn.Module):
    def __init__(self, n_feats, fusion_kernels):
        super().__init__()
        k1, k2 = fusion_kernels
        if any(k <= 0 or k % 2 == 0 for k in (k1, k2)):
            raise ValueError("fusion_kernels must contain two positive odd sizes.")
        self.conv0 = nn.Sequential(nn.Conv2d(n_feats, n_feats, 1, 1, 0), nn.GELU())
        self.att = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, k1, 1, k1 // 2, groups=n_feats),
            nn.Conv2d(n_feats, n_feats, k2, 1, k2 // 2, groups=n_feats),
            nn.Conv2d(n_feats, n_feats, 1, 1, 0),
        )
        self.conv1 = nn.Conv2d(n_feats, n_feats, 1, 1, 0)

    def forward(self, x):
        x = self.conv0(x)
        x = x * self.att(x)
        return self.conv1(x)


class ElementScale(nn.Module):
    def __init__(self, embed_dims, init_value, requires_grad=True):
        super().__init__()
        self.scale = nn.Parameter(
            init_value * torch.ones((1, embed_dims, 1, 1)), requires_grad=requires_grad
        )

    def forward(self, x):
        return x * self.scale


def build_act_layer(act_type):
    if act_type is None:
        return nn.Identity()
    if act_type == "SiLU":
        return nn.SiLU()
    if act_type == "ReLU":
        return nn.ReLU()
    return nn.GELU()


class ChannelAggregationFFNLite(nn.Module):
    def __init__(
        self, embed_dims, mlp_ratio, ffn_drop, kernel_size=3, act_type="GELU"
    ):
        super().__init__()
        hidden = int(embed_dims * mlp_ratio)
        self.fc1 = nn.Conv2d(embed_dims, hidden, 1)
        self.dwconv = nn.Conv2d(
            hidden, hidden, kernel_size, 1, kernel_size // 2, groups=hidden
        )
        self.act = build_act_layer(act_type)
        self.fc2 = nn.Conv2d(hidden, embed_dims, 1)
        self.drop = nn.Dropout(ffn_drop)
        self.decompose = nn.Conv2d(hidden, 1, 1)
        self.sigma = ElementScale(hidden, init_value=1e-05, requires_grad=True)
        self.decompose_act = build_act_layer(act_type)

    def feat_decompose(self, x):
        return x + self.sigma(x - self.decompose_act(self.decompose(x)))

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.feat_decompose(x)
        x = self.fc2(x)
        return self.drop(x)


class MultiScaleDepthwiseMixer(nn.Module):
    def __init__(self, in_channels, kernel_sizes):
        super().__init__()
        if in_channels % 4:
            raise ValueError("The four mixer branches need equal channel counts.")
        if len(kernel_sizes) != 4 or kernel_sizes[0] != 0 or any(
            k <= 0 or k % 2 == 0 for k in kernel_sizes[1:]
        ):
            raise ValueError("Use zero for the identity and three positive odd kernel sizes.")
        gc = in_channels // 4
        self.dwconv_hw = nn.Conv2d(
            gc, gc, kernel_size=kernel_sizes[1], padding=kernel_sizes[1] // 2, groups=gc
        )
        self.dwconv_w = nn.Conv2d(
            gc, gc, kernel_size=kernel_sizes[2], padding=kernel_sizes[2] // 2, groups=gc
        )
        self.dwconv_h = nn.Conv2d(
            gc, gc, kernel_size=kernel_sizes[3], padding=kernel_sizes[3] // 2, groups=gc
        )
        self.split_indexes = (gc, gc, gc, gc)

    def forward(self, x):
        x_id, x_hw, x_w, x_h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat(
            (x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)), dim=1
        )


class ContextHarnessingBlockLite(nn.Module):
    def __init__(
        self,
        hidden_dim,
        drop_path,
        drop_rate,
        mlp_ratio,
        group_width,
        kernel_sizes,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.norm1 = nn.BatchNorm2d(hidden_dim)
        self.norm2 = nn.BatchNorm2d(hidden_dim)
        self.is_block = MultiScaleDepthwiseMixer(hidden_dim, kernel_sizes)
        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(0.1 * torch.ones(hidden_dim))
        self.caffn = ChannelAggregationFFNLite(
            embed_dims=hidden_dim, ffn_drop=drop_rate, mlp_ratio=mlp_ratio
        )
        self.local_aggregation = LocalAggregationBlock(hidden_dim, mlp_ratio, group_width)
        self.norm_gefn = FeatureLayerNorm2d(hidden_dim)
        self.gated_ffn = GatedEnhancedFFNLite(
            hidden_dim, mlp_ratio=mlp_ratio, drop=drop_rate, group_width=group_width
        )

    def forward(self, x):
        residual = x
        x = self.norm1(x.contiguous())
        x = self.local_aggregation(x).contiguous()
        convs = self.gated_ffn(self.norm_gefn(x)).contiguous()
        x_isb = self.is_block(x).contiguous()
        x = x_isb + convs * self.skip_scale.view(1, self.hidden_dim, 1, 1)
        x = self.caffn(self.norm2(x))
        return x + residual


class ResidualFrequencyFusionBlock(nn.Module):
    def __init__(self, dim, mlp_ratio, drop, frequency_mode):
        super().__init__()
        if frequency_mode not in ("amp_phase", "phase_only"):
            raise ValueError(
                f"Unsupported frequency_mode: {frequency_mode}. Use 'amp_phase' or 'phase_only'."
            )
        self.frequency_mode = frequency_mode
        branch = max(1, int(dim * mlp_ratio))
        branch = min(branch, dim)
        self.spatial = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(dim, dim, 1, 1, 0),
        )
        self.amp_proj = nn.Sequential(
            nn.Conv2d(dim, branch, 1), nn.GELU(), nn.Conv2d(branch, dim, 1)
        )
        self.phase_proj = nn.Sequential(
            nn.Conv2d(dim, branch, 1), nn.GELU(), nn.Conv2d(branch, dim, 1)
        )
        self.fuse = nn.Conv2d(dim * 2, dim, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        residual = x
        spatial = self.spatial(x)
        fft = torch.fft.rfft2(x, norm="ortho")
        amp = torch.abs(fft)
        phase = torch.angle(fft)
        amp_before = amp
        if self.frequency_mode == "amp_phase":
            amp = self.amp_proj(amp)
        phase = self.phase_proj(phase)
        if self.frequency_mode == "phase_only":
            amp = amp_before
        rebuilt = torch.polar(amp.clamp_min(1e-06), torch.tanh(phase) * math.pi)
        freq = torch.fft.irfft2(rebuilt, s=x.shape[-2:], norm="ortho")
        out = self.fuse(torch.cat([spatial, freq], dim=1))
        out = self.drop(out)
        return residual + out


class DepthwisePointwiseConv(nn.Module):
    def __init__(self, in_ch, out_ch, act=None):
        super().__init__()
        layers = [nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch)]
        if act is not None:
            layers.append(act)
        layers.append(nn.Conv2d(in_ch, out_ch, 1, 1, 0))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


def _window_partition(x, window_h, window_w):
    b, c, h, w = x.shape
    pad_h = (window_h - h % window_h) % window_h
    pad_w = (window_w - w % window_w) % window_w
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    h_pad, w_pad = x.shape[-2:]
    x = x.view(b, c, h_pad // window_h, window_h, w_pad // window_w, window_w)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(-1, c, window_h, window_w)
    meta = (b, c, h, w, h_pad, w_pad, window_h, window_w)
    return (x, meta)


def _window_reverse(x, meta):
    b, c, h, w, h_pad, w_pad, window_h, window_w = meta
    x = x.view(b, h_pad // window_h, w_pad // window_w, c, window_h, window_w)
    x = x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, h_pad, w_pad)
    return x[:, :, :h, :w]


class ContextHarnessingResidualGroupLite(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        mlp_ratio,
        drop_path,
        drop_rate,
        kernel_sizes,
        group_width,
        fusion_kernels,
        use_frequency_fusion,
        frequency_mode,
        frequency_ratio,
        frequency_drop,
    ):
        super().__init__()
        self.body = nn.ModuleList(
            [
                ContextHarnessingBlockLite(
                    hidden_dim=dim,
                    drop_path=drop_path[i]
                    if isinstance(drop_path, (list, tuple))
                    else drop_path,
                    drop_rate=drop_rate,
                    mlp_ratio=mlp_ratio,
                    group_width=group_width,
                    kernel_sizes=kernel_sizes,
                )
                for i in range(depth)
            ]
        )
        self.overlap_fusion = CrossScaleOverlapFusionLite(dim, fusion_kernels)
        self.frequency_fusion = (
            ResidualFrequencyFusionBlock(
                dim,
                mlp_ratio=frequency_ratio,
                drop=frequency_drop,
                frequency_mode=frequency_mode,
            )
            if use_frequency_fusion
            else nn.Identity()
        )

    def forward(self, x):
        for blk in self.body:
            x = blk(x)
        x = self.overlap_fusion(x) + x
        return self.frequency_fusion(x)


class StripeGatedStereoInteraction(nn.Module):
    def __init__(self, c, interaction_mode, window_size, use_gate):
        super().__init__()
        self.scale = c ** (-0.5)
        self.interaction_mode = interaction_mode
        self.window_size = window_size
        self.use_gate = use_gate
        self.norm_l = FeatureLayerNorm2d(c)
        self.norm_r = FeatureLayerNorm2d(c)
        self.q_l = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.q_r = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.v_l = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.v_r = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        if use_gate:
            self.gate_r2l = nn.Sequential(nn.Conv2d(c * 2, c, 1, 1, 0), nn.Sigmoid())
            self.gate_l2r = nn.Sequential(nn.Conv2d(c * 2, c, 1, 1, 0), nn.Sigmoid())
        else:
            self.gate_r2l = nn.Identity()
            self.gate_l2r = nn.Identity()

    def _horizontal(self, x_l, x_r):
        q_l = self.q_l(self.norm_l(x_l)).permute(0, 2, 3, 1)
        q_r_t = self.q_r(self.norm_r(x_r)).permute(0, 2, 1, 3)
        v_l = self.v_l(x_l).permute(0, 2, 3, 1)
        v_r = self.v_r(x_r).permute(0, 2, 3, 1)
        attn = torch.matmul(q_l, q_r_t) * self.scale
        r2l = torch.matmul(torch.softmax(attn, dim=-1), v_r).permute(0, 3, 1, 2)
        l2r = torch.matmul(
            torch.softmax(attn.permute(0, 1, 3, 2), dim=-1), v_l
        ).permute(0, 3, 1, 2)
        return (r2l, l2r)

    def _vertical(self, x_l, x_r):
        x_l_t = x_l.transpose(2, 3)
        x_r_t = x_r.transpose(2, 3)
        r2l_t, l2r_t = self._horizontal(x_l_t, x_r_t)
        return (r2l_t.transpose(2, 3), l2r_t.transpose(2, 3))

    def _local_cross_attention(self, x_l, x_r, window_h, window_w):
        x_l_w, meta = _window_partition(x_l, window_h, window_w)
        x_r_w, _ = _window_partition(x_r, window_h, window_w)
        h_r2l, h_l2r = self._horizontal(x_l_w, x_r_w)
        v_r2l, v_l2r = self._vertical(x_l_w, x_r_w)
        msg_r2l = _window_reverse(h_r2l + v_r2l, meta)
        msg_l2r = _window_reverse(h_l2r + v_l2r, meta)
        return (msg_r2l, msg_l2r)

    def _cross_attention(self, x_l, x_r):
        if self.interaction_mode == "full":
            h_r2l, h_l2r = self._horizontal(x_l, x_r)
            v_r2l, v_l2r = self._vertical(x_l, x_r)
            return (h_r2l + v_r2l, h_l2r + v_l2r)
        if self.interaction_mode == "window":
            ws = self.window_size
            return self._local_cross_attention(x_l, x_r, ws, ws)
        if self.interaction_mode == "stripe":
            stripe_h = self.window_size
            return self._local_cross_attention(x_l, x_r, stripe_h, x_l.shape[-1])
        raise ValueError(
            f"Unsupported stereo interaction_mode: {self.interaction_mode}"
        )

    def forward(self, x_l, x_r):
        msg_r2l, msg_l2r = self._cross_attention(x_l, x_r)
        if self.use_gate:
            gate_r2l = self.gate_r2l(torch.cat([x_l, msg_r2l], dim=1))
            gate_l2r = self.gate_l2r(torch.cat([x_r, msg_l2r], dim=1))
            msg_r2l = msg_r2l * gate_r2l
            msg_l2r = msg_l2r * gate_l2r
        return (x_l + msg_r2l, x_r + msg_l2r)


class StereoIdentity(nn.Module):
    def forward(self, x_l, x_r):
        return (x_l, x_r)


class FGESR(nn.Module):
    def __init__(
        self,
        *,
        embed_dim,
        depths,
        mlp_ratio,
        group_width,
        kernel_sizes,
        fusion_kernels,
        drop_rate,
        drop_path_rate,
        resi_connection,
        use_frequency_fusion,
        frequency_mode,
        frequency_ratio,
        frequency_drop,
        use_stereo_interaction,
        sbcam_mode,
        sbcam_window_size,
        sbcam_use_gate,
        fusion_every,
        projection_dim,
        dgasu_width,
        dgasu_blocks,
        sampler_heads,
        sampler_points,
        rgb_hidden_dim,
        rgb_mean,
        img_range,
        legacy_compat,
        in_chans=3,
    ):
        super().__init__()
        if not isinstance(legacy_compat, bool):
            raise ValueError("legacy_compat must be a boolean.")
        if not depths or any(d < 1 for d in depths):
            raise ValueError("depths must specify positive group depths.")
        if group_width < 1 or fusion_every < 1 or sbcam_window_size < 1:
            raise ValueError("Group width, fusion interval and window size must be positive.")
        if len(rgb_mean) != in_chans or img_range <= 0:
            raise ValueError("Provide a mean per channel and a positive image range.")
        self.legacy_compat = legacy_compat
        self.img_range = img_range
        self.fusion_every = fusion_every
        self.use_frequency_fusion = bool(use_frequency_fusion)
        self.frequency_mode = frequency_mode
        self.use_stereo_interaction = bool(use_stereo_interaction)
        if in_chans != 3:
            raise NotImplementedError("FGESR currently assumes RGB input.")
        self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        self.conv_first = DepthwisePointwiseConv(
            in_chans, embed_dim, act=nn.LeakyReLU(negative_slope=0.1, inplace=True)
        )
        self.num_groups = len(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, max(1, sum(depths)))]
        self.chrg_groups = nn.ModuleList()
        self.stereo_interactions = nn.ModuleList()
        offset = 0
        for depth in depths:
            group_dpr = dpr[offset : offset + depth]
            offset += depth
            self.chrg_groups.append(
                ContextHarnessingResidualGroupLite(
                    dim=embed_dim,
                    depth=depth,
                    mlp_ratio=mlp_ratio,
                    drop_path=group_dpr,
                    drop_rate=drop_rate,
                    kernel_sizes=kernel_sizes,
                    group_width=group_width,
                    fusion_kernels=fusion_kernels,
                    frequency_ratio=frequency_ratio,
                    frequency_drop=frequency_drop,
                    use_frequency_fusion=self.use_frequency_fusion,
                    frequency_mode=self.frequency_mode,
                )
            )
            self.stereo_interactions.append(
                StripeGatedStereoInteraction(
                    embed_dim,
                    interaction_mode=sbcam_mode,
                    window_size=sbcam_window_size,
                    use_gate=sbcam_use_gate,
                )
                if self.use_stereo_interaction
                else StereoIdentity()
            )
        self.conv_after_body = (
            DepthwisePointwiseConv(embed_dim, embed_dim)
            if resi_connection == "1conv"
            else nn.Identity()
        )
        self.conv_before_upsample = DepthwisePointwiseConv(
            embed_dim, projection_dim, act=nn.LeakyReLU(negative_slope=0.1, inplace=True)
        )
        self.upsample = DGASU_v5(
            projection_dim,
            width=dgasu_width,
            blocks=dgasu_blocks,
            sampler_heads=sampler_heads,
            sampler_points=sampler_points,
            rgb_hidden_dim=rgb_hidden_dim,
            legacy_compat=legacy_compat,
        )

    def forward(self, x, coord, cell):
        b, _, h, w = x.shape
        x_l = x[:, :3, :, :]
        x_r = x[:, 3:, :, :]
        pair = torch.stack([x_l, x_r], dim=1)
        pair = rearrange(pair, "b t c h w -> (b t) c h w")
        self.mean = self.mean.type_as(pair)
        inp = (pair - self.mean) * self.img_range
        feat = self.conv_first(inp)
        if self.legacy_compat:
            feat_l, feat_r = torch.chunk(feat, 2, dim=0)
        else:
            feat_l, feat_r = (feat[0::2], feat[1::2])
        for idx, (group, fusion) in enumerate(
            zip(self.chrg_groups, self.stereo_interactions)
        ):
            feat_l = group(feat_l)
            feat_r = group(feat_r)
            if (idx + 1) % self.fusion_every == 0:
                feat_l, feat_r = fusion(feat_l, feat_r)
        if self.legacy_compat:
            feat = torch.cat([feat_l, feat_r], dim=0)
        else:
            feat = rearrange(
                torch.stack([feat_l, feat_r], dim=1), "b t c h w -> (b t) c h w"
            )
        feat = self.conv_after_body(feat) + self.conv_first(inp)
        feat = self.conv_before_upsample(feat)
        out = self.upsample(feat, inp, coord, cell)
        out = out / self.img_range + self.mean
        return rearrange(out, "(b t) c h w -> b (t c) h w", t=2)

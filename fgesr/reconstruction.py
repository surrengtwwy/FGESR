import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange


def make_coord(shape):
    coord_seqs = []
    for i, n in enumerate(shape):
        r = 1 / n
        seq = -1 + r + 2 * r * torch.arange(n).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(coord_seqs, indexing="ij"), dim=-1)
    return ret


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-05):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        out = (x - mean) / (std + self.eps)
        out = self.weight * out + self.bias
        return out


class simple_attn(nn.Module):
    def __init__(self, midc, heads):
        super().__init__()
        if heads < 1 or midc % heads or midc // heads < 2:
            raise ValueError("Each attention head needs at least two equally split channels.")
        self.headc = midc // heads
        self.heads = heads
        self.midc = midc
        self.qkv_proj = nn.Conv2d(midc, 3 * midc, 1)
        self.o_proj1 = nn.Conv2d(midc, midc, 1)
        self.o_proj2 = nn.Conv2d(midc, midc, 1)
        self.kln = LayerNorm((self.heads, 1, self.headc))
        self.vln = LayerNorm((self.heads, 1, self.headc))
        self.act = nn.GELU()

    def forward(self, x, name="0"):
        B, C, H, W = x.shape
        bias = x
        qkv = (
            self.qkv_proj(x)
            .permute(0, 2, 3, 1)
            .reshape(B, H * W, self.heads, 3 * self.headc)
        )
        qkv = qkv.permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)
        k = self.kln(k)
        v = self.vln(v)
        v = torch.matmul(k.transpose(-2, -1), v) / (H * W)
        v = torch.matmul(q, v)
        v = v.permute(0, 2, 1, 3).reshape(B, H, W, C)
        ret = v.permute(0, 3, 1, 2) + bias
        bias = self.o_proj2(self.act(self.o_proj1(ret))) + bias
        return bias


class DeformableAttnSampler(nn.Module):
    def __init__(self, dim, n_heads, n_points):
        super().__init__()
        if n_heads < 1 or n_points < 1 or dim < 1 or dim % n_heads:
            raise ValueError("Use positive sampling sizes and split channels evenly across heads.")
        self.dim = dim
        self.n_heads = n_heads
        self.n_points = n_points
        self.d_head = dim // n_heads
        self.offset_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, n_heads * n_points * 2),
        )
        self.attn_weight = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, n_heads * n_points),
        )
        self.v_proj = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Linear(dim, dim)
        self._init_parameters()

    def _init_parameters(self):
        for m in self.offset_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0.1)
        for m in self.attn_weight.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, q_feat, ref_points, kv_feat):
        B, C, H, W = kv_feat.shape
        _, _, h, w = q_feat.shape
        q_feat_flat = q_feat.flatten(2).permute(0, 2, 1)
        N = h * w
        ref_points_flat = ref_points.flip(-1).view(B, N, 2)
        v = self.v_proj(kv_feat)
        delta = self.offset_mlp(q_feat_flat).view(B, N, self.n_heads, self.n_points, 2)
        attn_raw = self.attn_weight(q_feat_flat).view(B, N, self.n_heads, self.n_points)
        attn = F.softmax(attn_raw, dim=-1)
        sampling_locations = ref_points_flat.unsqueeze(2).unsqueeze(3) + delta
        sampling_locations = sampling_locations.permute(0, 2, 1, 3, 4)
        sampling_locations = sampling_locations.reshape(
            B * self.n_heads, N * self.n_points, 2
        )
        v = v.view(B, self.n_heads, self.d_head, H, W)
        v = v.permute(0, 1, 3, 4, 2).reshape(B * self.n_heads, H, W, self.d_head)
        sampling_locations = sampling_locations.unsqueeze(1)
        sampled_feat = F.grid_sample(
            v.permute(0, 3, 1, 2),
            sampling_locations,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled_feat = sampled_feat.squeeze(2)
        sampled_feat = sampled_feat.view(B, self.n_heads, self.d_head, N, self.n_points)
        sampled_feat = sampled_feat.permute(0, 3, 1, 4, 2)
        attn = attn.permute(0, 1, 2, 3).unsqueeze(-1)
        weighted_feat = (attn * sampled_feat).sum(dim=3)
        weighted_feat = weighted_feat.reshape(B, N, self.dim)
        out = self.out_proj(weighted_feat)
        out = out.permute(0, 2, 1).view(B, C, h, w)
        return out


class DGASU_v5(nn.Module):
    def __init__(
        self, in_dim, *, width, blocks, sampler_heads, sampler_points,
        rgb_hidden_dim, legacy_compat,
    ):
        super().__init__()
        self.legacy_compat = legacy_compat
        self.width = width
        self.conv00 = nn.Conv2d((in_dim + 2) * 4 + 2, self.width, 1)
        self.deform_sampler = DeformableAttnSampler(in_dim, sampler_heads, sampler_points)
        self.conv0 = simple_attn(self.width, blocks)
        self.conv1 = simple_attn(self.width, blocks)
        self.fc1 = nn.Conv2d(self.width, rgb_hidden_dim, 1)
        self.fc2 = nn.Conv2d(rgb_hidden_dim, 3, 1)

    def query_rgb(self, coord, cell):
        feat_l, feat_r = (self.feat_l, self.feat_r)
        coord = coord.to(feat_l.device)
        cell = cell.to(feat_l.device)
        pos_lr = (
            make_coord(feat_l.shape[-2:])
            .to(feat_l.device)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .expand(feat_l.shape[0], 2, *feat_l.shape[-2:])
        )
        rx = 2 / feat_l.shape[-2] / 2
        ry = 2 / feat_l.shape[-1] / 2
        vx_lst = [-1, 1]
        vy_lst = [-1, 1]
        eps_shift = 1e-06
        rel_coords = []
        l_s = []
        r_s = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, :, 0] += vx * rx + eps_shift
                coord_[:, :, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-06, 1 - 1e-06)
                f_l = F.grid_sample(
                    feat_l, coord_.flip(-1), mode="nearest", align_corners=False
                )
                f_r = F.grid_sample(
                    feat_r, coord_.flip(-1), mode="nearest", align_corners=False
                )
                f_l = f_l + self.deform_sampler(f_l, coord_, feat_r)
                f_r = f_r + self.deform_sampler(f_r, coord_, feat_l)
                old_coord = F.grid_sample(
                    pos_lr, coord_.flip(-1), mode="nearest", align_corners=False
                )
                rel_coord = coord.permute(0, 3, 1, 2) - old_coord
                rel_coord[:, 0, :, :] *= feat_l.shape[-2]
                rel_coord[:, 1, :, :] *= feat_l.shape[-1]
                area = torch.abs(rel_coord[:, 0, :, :] * rel_coord[:, 1, :, :])
                areas.append(area + 1e-09)
                rel_coords.append(rel_coord)
                l_s.append(f_l)
                r_s.append(f_r)
        rel_cell = cell.clone()
        if self.legacy_compat:
            rel_cell[:, :, 0] *= feat_l.shape[-2]
            rel_cell[:, :, 1] *= feat_l.shape[-1]
        else:
            rel_cell[..., 0] *= feat_l.shape[-2]
            rel_cell[..., 1] *= feat_l.shape[-1]
        tot_area = torch.stack(areas).sum(dim=0)
        t = areas[0]
        areas[0] = areas[3]
        areas[3] = t
        t = areas[1]
        areas[1] = areas[2]
        areas[2] = t
        for index, area in enumerate(areas):
            l_s[index] = l_s[index] * (area / tot_area).unsqueeze(1)
            r_s[index] = r_s[index] * (area / tot_area).unsqueeze(1)
        grid_l = torch.cat([*rel_coords, *l_s, rel_cell.permute(0, 3, 1, 2)], dim=1)
        grid_r = torch.cat([*rel_coords, *r_s, rel_cell.permute(0, 3, 1, 2)], dim=1)
        x_l = self.conv00(grid_l)
        x_r = self.conv00(grid_r)
        x_l = self.conv0(x_l, 0)
        x_r = self.conv1(x_r, 0)
        ret_l = self.fc2(F.gelu(self.fc1(x_l)))
        ret_r = self.fc2(F.gelu(self.fc1(x_r)))
        ret_l = ret_l + F.grid_sample(
            self.inp_l,
            coord.flip(-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        ret_r = ret_r + F.grid_sample(
            self.inp_r,
            coord.flip(-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return torch.cat([ret_l, ret_r], dim=1)

    def forward(self, feat, inp, coord, cell):
        bs, h, w, _ = coord.shape
        self.feat_l, self.feat_r = torch.chunk(
            rearrange(feat, "(b t) c h w -> b (t c) h w", t=2), 2, dim=1
        )
        self.inp_l, self.inp_r = torch.chunk(
            rearrange(inp, "(b t) c h w -> b (t c) h w", t=2), 2, dim=1
        )
        res = self.query_rgb(coord, cell)
        res = rearrange(res, " b (t c) h w -> (b t) c h w", t=2)
        return res

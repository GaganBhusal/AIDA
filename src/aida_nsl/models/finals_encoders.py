"""Temporal and anatomical landmark encoders for both finals tasks."""

import torch
from torch import nn

from aida_nsl.data.landmarks_spec import EYE_NOSE_FACE_IDX, FINGER_JOINTS_LOCAL, LIP_FACE_IDX


class TemporalBlock(nn.Module):
    """Residual time-channel separable convolution at the original frame rate."""

    def __init__(self, width: int, kernel: int, dropout: float):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("Temporal kernels must be positive and odd")
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.mix = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout))

    def forward(self, h, valid):
        x = (self.norm(h) * valid).transpose(1, 2)
        return (h + self.mix(self.depthwise(x).transpose(1, 2))) * valid


class QuartzNetEncoder(nn.Module):
    """Lightweight QuartzNet-style encoder with progressively wider temporal filters."""

    def __init__(self, in_dim, width, stages, kernel, dropout):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.ModuleList(
            TemporalBlock(width, kernel + 4 * i, dropout) for i in range(stages)
        )

    def forward(self, x, mask=None):
        valid = mask.unsqueeze(-1) if mask is not None else 1.0
        h = self.stem(x) * valid
        for block in self.blocks:
            h = block(h, valid)
        return h, mask


def _adjacency(size, paths):
    neighbors = torch.zeros(size, size)
    for path in paths:
        for a, b in zip(path, path[1:]):
            neighbors[a, b] = neighbors[b, a] = 1
    return neighbors / neighbors.sum(1, keepdim=True).clamp_min(1)


class RegionGraph(nn.Module):
    """Mix anatomical neighbors and temporal neighbors before learned joint pooling."""

    def __init__(self, adjacency, width):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.self_proj = nn.Linear(10, width)
        self.neighbor_proj = nn.Linear(10, width, bias=False)
        self.temporal = nn.Conv2d(width, width, (5, 1), padding=(2, 0), groups=width)
        self.salience = nn.Linear(width, 1)

    def forward(self, nodes, valid):
        neighbors = torch.matmul(self.adjacency, nodes)
        h = torch.nn.functional.silu(self.self_proj(nodes) + self.neighbor_proj(neighbors))
        h = h * valid
        h = h + self.temporal(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        weights = self.salience(h).softmax(dim=2)
        return (weights * h).sum(dim=2)


class RegionSTGCNEncoder(nn.Module):
    """Spatial-temporal graph streams for two hands, face and upper body."""

    def __init__(self, in_dim, width, stages, kernel, dropout):
        super().__init__()
        if in_dim != 830:
            raise ValueError("Region ST-GCN expects kinematic_80 features")
        hand = _adjacency(21, [[0, *joints] for joints in FINGER_JOINTS_LOCAL.values()] + [[5, 9, 13, 17]])
        face_ids = LIP_FACE_IDX + EYE_NOSE_FACE_IDX
        face_paths = [
            [61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 61],
            [78, 81, 13, 311, 308, 318, 14, 88, 78],
            [61, 78], [291, 308], [0, 1, 6], [33, 133, 6, 362, 263],
            [33, 70, 107, 133], [263, 300, 336, 362],
        ]
        face = _adjacency(30, [[face_ids.index(i) for i in path] for path in face_paths])
        pose = _adjacency(8, [[4, 2, 0, 1, 3, 5], [0, 6, 7, 1]])
        inner = max(8, width // 8)
        self.streams = nn.ModuleList(RegionGraph(adj, inner) for adj in (hand, hand.clone(), face, pose))
        self.fuse = nn.Sequential(nn.Linear(4 * inner + 30, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.ModuleList(TemporalBlock(width, kernel, dropout) for _ in range(stages))

    def forward(self, x, mask=None):
        batch, frames, _ = x.shape
        motion = x[..., :720].reshape(batch, frames, 3, 80, 3).transpose(2, 3).flatten(-2)
        nodes = torch.cat((motion, x[..., 720:800].unsqueeze(-1)), dim=-1)
        valid = mask.unsqueeze(-1) if mask is not None else 1.0
        node_mask = mask[:, :, None, None] if mask is not None else 1.0
        parts = nodes.split((21, 21, 30, 8), dim=2)
        regions = [stream(part, node_mask) for part, stream in zip(parts, self.streams)]
        h = self.fuse(torch.cat([*regions, x[..., 800:]], dim=-1)) * valid
        for block in self.blocks:
            h = block(h, valid)
        return h, mask

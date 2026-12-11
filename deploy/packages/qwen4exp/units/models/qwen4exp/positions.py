"""Qwen4Exp image/text mRoPE positions and partial NeoX rotation for sparse attention."""

import torch


def prompt_positions(token_count, image_spans, merge, device=None):
    """Build one unpadded prompt and the first generated token's position."""
    if token_count < 1 or merge < 1:
        raise ValueError("expected a nonempty prompt and positive merge size")
    positions = torch.empty((3, token_count), device=device, dtype=torch.long)
    end = pos = 0
    for start, (t, h, w) in image_spans:
        if t != 1 or min(h, w) < 1 or h % merge or w % merge:
            raise ValueError("expected a spatially divisible single-image grid")
        h, w = h // merge, w // merge
        if start < end or start + h * w > token_count:
            raise ValueError("image span is outside prompt or overlaps preceding image")
        positions[:, end:start] = torch.arange(pos, pos + start - end, device=device)
        pos += start - end
        end = start + h * w
        rows = torch.arange(h * w, device=device)
        positions[0, start:end] = pos
        positions[1, start:end] = pos + rows // w
        positions[2, start:end] = pos + rows % w
        pos += max(h, w)
    positions[:, end:] = torch.arange(pos, pos + token_count - end, device=device)
    return positions, pos + token_count - end


def rotary_table(positions, head_dim, rope, dtype):
    """Frequency width follows main attention even for compressed indexer heads."""
    width = int(head_dim * rope["partial_rotary_factor"])
    sections = rope["mrope_section"]
    if (
        not rope["mrope_interleaved"]
        or len(sections) != 3
        or sum(sections) * 2 != width
        or positions.ndim != 2
        or positions.shape[0] != 3
        or width < 2
    ):
        raise ValueError("invalid interleaved partial rotary layout")
    inv = rope["rope_theta"] ** (
        -torch.arange(0, width, 2, device=positions.device).float() / width
    )
    axes = torch.zeros(width // 2, dtype=torch.long, device=positions.device)
    axes[1 : 3 * sections[1] : 3] = 1
    axes[2 : 3 * sections[2] : 3] = 2
    angles = positions.index_select(0, axes).T.float() * inv
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rotary(x, table):
    cos, sin = table
    half = cos.shape[-1]
    if (
        x.ndim != 3
        or x.shape[0] != cos.shape[0]
        or x.shape[-1] < 2 * half
        or sin.shape != cos.shape
    ):
        raise ValueError("incompatible rotary table or head layout")
    a, b = x[..., :half], x[..., half : 2 * half]
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat((a * c - b * s, b * c + a * s, x[..., 2 * half :]), dim=-1)

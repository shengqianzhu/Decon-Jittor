"""Three-dimensional shifted-window attention. Internal layout is B,D,H,W,C."""
from functools import lru_cache
import numpy as np
import jittor as jt
from jittor import nn


def partition(x, w):
    b, d, h, k, c = x.shape
    return x.reshape((b, d//w, w, h//w, w, k//w, w, c)).transpose(
        (0, 1, 3, 5, 2, 4, 6, 7)).reshape((-1, w**3, c))


def restore(x, shape, w):
    b, d, h, k, c = shape
    return x.reshape((b, d//w, h//w, k//w, w, w, w, c)).transpose(
        (0, 1, 4, 2, 5, 3, 6, 7)).reshape(shape)


@lru_cache(maxsize=12)
def geometry(n, w, shift, maximum):
    # The input is cubic. Mark padded keys and prevent attention across cyclic seams.
    size = ((n+w-1)//w)*w
    coords = np.indices((size,)*3)
    valid = (coords < n).all(axis=0)
    valid = np.roll(valid, (-shift,)*3, (0, 1, 2))
    zones = (coords >= size-shift).astype(np.int32)
    zones = zones[0]*4 + zones[1]*2 + zones[2]

    def windows(a):
        return a.reshape((size//w, w)*3).transpose(0, 2, 4, 1, 3, 5).reshape(-1, w**3)

    z = windows(zones)
    blocked = (z[:, :, None] != z[:, None, :]) | ~windows(valid)[:, None, :]
    p = np.indices((w,)*3).reshape(3, -1)
    delta = p[:, :, None] - p[:, None, :] + maximum - 1
    side = 2*maximum - 1
    index = (delta[0]*side**2 + delta[1]*side + delta[2]).astype(np.int32)
    return index, np.where(blocked, -100., 0.).astype(np.float32)


class SwinBlock(nn.Module):
    def __init__(self, c, heads, window, shifted):
        super().__init__()
        self.heads, self.window, self.shifted = heads, window, shifted
        self.norm1, self.norm2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv = nn.Linear(c, 3*c)
        self.proj = nn.Linear(c, c)
        self.bias = jt.zeros(((2*window-1)**3, heads))
        self.fc1, self.fc2 = nn.Linear(c, 4*c), nn.Linear(4*c, c)

    def execute(self, x):
        b, n, _, _, c = x.shape
        w, heads = min(n, self.window), self.heads
        shift = w//2 if self.shifted and n > w else 0
        index, mask = geometry(n, w, shift, self.window)
        z = self.norm1(x)
        padded = ((n+w-1)//w)*w
        if padded != n:
            z = z.reindex([b, padded, padded, padded, c], ["i0","i1","i2","i3","i4"])
        if shift:
            z = jt.roll(z, (-shift,)*3, (1,2,3))
        seq = partition(z, w)
        tokens = w**3
        qkv = self.qkv(seq).reshape((-1, tokens, 3, heads, c//heads)).transpose((2,0,3,1,4))
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = jt.matmul(q, k.transpose((0,1,3,2))) * (c//heads)**-0.5
        rel = self.bias[jt.array(index.reshape(-1))].reshape((tokens,tokens,heads))
        scores = scores + rel.transpose((2,0,1)).unsqueeze(0)
        scores = scores.reshape((b, -1, heads, tokens, tokens))
        scores = scores + jt.array(mask).stop_grad().reshape((1,-1,1,tokens,tokens))
        attn = nn.softmax(scores.reshape((-1,heads,tokens,tokens)), dim=-1)
        y = jt.matmul(attn, v).transpose((0,2,1,3)).reshape((-1,tokens,c))
        y = restore(self.proj(y), z.shape, w)
        if shift:
            y = jt.roll(y, (shift,)*3, (1,2,3))
        x = x + y[:, :n, :n, :n, :]
        return x + self.fc2(nn.gelu(self.fc1(self.norm2(x))))


class Stage(nn.Module):
    def __init__(self, c, heads, depth, window):
        super().__init__()
        self.blocks = nn.Sequential(*[SwinBlock(c, heads, window, i % 2) for i in range(depth)])
        self.norm = nn.LayerNorm(8*c)
        self.reduce = nn.Linear(8*c, 2*c, bias=False)

    def execute(self, x):
        y = self.blocks(x)
        # Merge eight neighboring tokens, then halve the concatenated channel count twice.
        merged = partition(y, 2).reshape((y.shape[0], *[s//2 for s in y.shape[1:4]], -1))
        return y, self.reduce(self.norm(merged))


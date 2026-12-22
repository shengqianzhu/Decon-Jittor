"""Four Swin stages and a residual convolutional decoder."""
import jittor as jt
from jittor import nn
from .swin_transformer import Stage


class Residual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1, bias=False),
                                  nn.InstanceNorm3d(cout), nn.ReLU(),
                                  nn.Conv3d(cout, cout, 3, padding=1, bias=False),
                                  nn.InstanceNorm3d(cout))
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else None

    def execute(self, x):
        return nn.relu(self.body(x) + (x if self.skip is None else self.skip(x)))


class Up(nn.Module):
    """Non-overlapping 2x2x2 transposed convolution via subvoxel rearrangement."""
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Conv3d(cin, 8*cout, 1, bias=False)

    def execute(self, x):
        b, _, d, h, w = x.shape
        z = self.proj(x).reshape((b, -1, 2, 2, 2, d, h, w))
        return z.transpose((0,1,5,2,6,3,7,4)).reshape((b, -1, d*2, h*2, w*2))


class SwinUNETR(nn.Module):
    def __init__(self, classes, width=48, depths=(2,2,2,2), window=7, heads=(3,6,12,24)):
        super().__init__()
        self.stem = Residual(1, width)
        self.embed = nn.Conv3d(1, width, 2, stride=2)
        for i in range(4):
            c = width * 2**i
            if c % heads[i]:
                raise ValueError("Stage channels must be divisible by attention heads")
            setattr(self, f"stage{i}", Stage(c, heads[i], depths[i], window))
            setattr(self, f"skip{i}", Residual(c, c))
        self.bridge = Residual(width*16, width*16)
        for i in range(5):
            c = width * 2**max(i-1, 0)
            setattr(self, f"up{i}", Up(c*2 if i else c, c))
            setattr(self, f"decode{i}", Residual(c*2, c))
        self.head = nn.Conv3d(width, classes, 1)

    def execute(self, image):
        if len(set(image.shape[2:])) != 1 or image.shape[2] % 32:
            raise ValueError("Use cubic patches with side divisible by 32")
        skips = [self.stem(image)]
        x = self.embed(image).transpose((0,2,3,4,1))
        for i in range(4):
            y, x = getattr(self, f"stage{i}")(x)
            skips.append(getattr(self, f"skip{i}")(y.transpose((0,4,1,2,3))))
        x = self.bridge(x.transpose((0,4,1,2,3)))
        for i in reversed(range(5)):
            x = getattr(self, f"up{i}")(x)
            x = getattr(self, f"decode{i}")(jt.concat([x, skips[i]], dim=1))
        return self.head(x), x


"""Native Jittor CPU check using a reduced Swin encoder and four supervision regions."""
import numpy as np
import jittor as jt
from networks.swin_unetr import SwinUNETR
from utils.incremental import expand
from utils.losses import components


def main():
    jt.flags.use_cuda = 0
    jt.set_global_seed(42)
    # One voxel for each region.
    labels = jt.array(np.array([3,0,0,3], np.int32).reshape(1,1,1,4))
    teacher = jt.array(np.array([[2,0,2,0],[0,2,0,2],[0,0,0,0]], np.float32).reshape(1,3,1,1,4))
    f = jt.array(np.array([[0]*4,[1]*4], np.float32).reshape(1,2,1,1,4))
    outputs = (jt.zeros((1,5,1,1,4)), f)
    prev = (teacher, 1-f)
    parts = components(outputs, labels, prev)
    for name in ("ccb", "ocb", "bgp"):
        np.testing.assert_allclose(parts[name].item(), np.log(2), atol=1e-5)
    np.testing.assert_allclose(parts["kd"].item(), .2485099, atol=1e-5)
    assert parts["pgfr"].item() < 1e-5
    np.testing.assert_allclose(components(outputs, labels, prev, source_anchor=True)["pgfr"].item(), .3, atol=1e-5)

    opts = dict(width=3, heads=[1,2,4,8], depths=[2,1,1,1], window=3)
    old = SwinUNETR(3, **opts)
    old.eval()
    net = SwinUNETR(5, **opts)
    expand(net, old)
    x = jt.randn((1,1,32,32,32)).stop_grad()
    y = jt.array(np.random.default_rng(1).choice([0,3,4], (1,32,32,32)).astype(np.int32))
    with jt.no_grad():
        previous = old(x)
    out = net(x)
    np.testing.assert_allclose(out[0][:,:3].numpy(), previous[0].numpy(), atol=1e-4)
    opt = jt.optim.SGD(net.parameters(), lr=.01, momentum=.9)
    before = net.head.weight.numpy().copy()
    loss = sum(components(out, y, previous).values())
    assert np.isfinite(loss.item())
    opt.step(loss)
    after = net.head.weight.numpy()
    assert np.isfinite(after).all() and not np.array_equal(before, after)
    print("CPU smoke check passed")


if __name__ == "__main__":
    main()


"""Train the initial model followed by each incremental step."""
import argparse
from pathlib import Path
import math
import numpy as np
from dataset.dataset_incremental import batches, manifest
from utils.config import config
from utils.incremental import PROTOCOLS, schedule, expand


def fit_step(jt, args, cfg, keys, step, old, seen, teacher):
    from networks.swin_unetr import SwinUNETR
    from utils.losses import components

    rng = np.random.default_rng(cfg["seed"] + step)
    jt.set_global_seed(cfg["seed"] + step)
    net = SwinUNETR(seen+1, **cfg["model"])
    if teacher is not None:
        teacher.eval()
        expand(net, teacher)
    net.train()
    opt = jt.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=cfg["momentum"])
    for epoch in range(cfg["epochs"]):
        losses = []
        for x, y in batches(args.data, keys, cfg, old, seen, rng):
            inputs = jt.array(x).stop_grad()
            with jt.no_grad():
                previous = teacher(inputs) if teacher is not None else None
            parts = components(net(inputs), jt.array(y).stop_grad(), previous,
                               cfg["margin"], args.source_anchor)
            loss = sum(part * cfg["weights"][name] for name, part in parts.items())
            value = float(loss.item())
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss at step {step}, epoch {epoch}")
            opt.step(loss)
            losses.append(value)
        print(f"step={step} classes={seen} epoch={epoch+1} loss={np.mean(losses):.6f}", flush=True)
    path = args.output/f"step_{step}.pkl"
    jt.save(dict(model=net.state_dict(), config=cfg, seen=seen, protocol=args.protocol,
                 step=step, source_anchor=args.source_anchor), str(path))
    print(f"Saved {path}", flush=True)
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="4-4")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-anchor", action="store_true", help="Use CL_area's old feature as PGFR anchor")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    keys = manifest(args.data, cfg)["train"]
    import jittor as jt
    jt.flags.use_cuda = int(not args.cpu)
    args.output.mkdir(parents=True, exist_ok=False)
    teacher, old = None, 0
    for step, seen in enumerate(schedule(args.protocol)):
        teacher = fit_step(jt, args, cfg, keys, step, old, seen, teacher)
        old = seen


if __name__ == "__main__":
    main()


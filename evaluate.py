"""Full-volume evaluation of one trusted incremental checkpoint."""
import argparse
import json
from pathlib import Path
from dataset.dataset_incremental import load, manifest
from utils.metrics import sliding_window, dice, report
from utils.incremental import schedule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    import jittor as jt
    from networks.swin_unetr import SwinUNETR
    jt.flags.use_cuda = int(not args.cpu)
    state = jt.load(args.checkpoint)
    cfg, seen = state["config"], state["seen"]
    cases = manifest(args.data, cfg)["test"]
    model = SwinUNETR(seen+1, **cfg["model"])
    model.load_state_dict(state["model"])
    model.eval()

    def predict(x):
        return model(jt.array(x))[0].numpy()

    rows = []
    with jt.no_grad():
        for case in cases:
            x, y = load(args.data, case)
            mask = sliding_window(x, cfg["patch"], seen+1, predict)
            rows.append(dice(mask, y, seen))
    print(json.dumps(report(rows, schedule(state["protocol"])[0]), indent=2))


if __name__ == "__main__":
    main()


from pathlib import Path
import yaml


def config(file):
    cfg = yaml.safe_load(Path(file).read_text(encoding="utf8"))
    if len(set(cfg["labels"])) != 8 or min(cfg["labels"]) <= 0:
        raise ValueError("Expected eight distinct positive organ IDs")
    if cfg["patch"] < 32 or cfg["patch"] % 32 or min(cfg["epochs"], cfg["batch_size"]) < 1:
        raise ValueError("Use a multiple of 32 and positive batch size/epochs")
    m = cfg["model"]
    if len(m["depths"]) != 4 or len(m["heads"]) != 4 or min(*m["depths"], *m["heads"], m["window"], m["width"]) <= 0:
        raise ValueError("Expected four valid Swin stages")
    if set(cfg["weights"]) != {"ce", "kd", "pgfr", "ccb", "ocb", "bgp"}:
        raise ValueError("Specify all six loss coefficients")
    return cfg


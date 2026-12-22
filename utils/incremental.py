"""Class schedules and checkpoint transfer."""
PROTOCOLS = ("4-4", "4-2", "4-1", "7-1", "2-2")
ORGANS = ("spleen", "right kidney", "left kidney", "gallbladder",
          "esophagus", "pancreas", "liver", "stomach")


def schedule(name):
    if name not in PROTOCOLS:
        raise ValueError(name)
    base, step = map(int, name.split("-"))
    return list(range(base, 9, step))


def expand(student, teacher):
    """Retain old logits exactly at initialization, including background."""
    import jittor as jt
    target = student.state_dict()
    state = teacher.state_dict()
    if set(state) != set(target):
        raise ValueError("Teacher/student keys differ")
    for key, value in state.items():
        if key in ("head.weight", "head.bias"):
            value = jt.concat([value, target[key][value.shape[0]:]], dim=0)
        if tuple(value.shape) != tuple(target[key].shape):
            raise ValueError(f"Shape mismatch for {key}")
        target[key] = value.clone().detach()
    student.load_state_dict(target)
    student.train()


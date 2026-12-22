"""Region-wise supervision, masked distillation and feature rectification."""
import jittor as jt
from jittor import nn
from .prototypes import vectors, prototype_loss


def boost(logits, target, candidates, region):
    # Candidates include background, unless background itself is the target.
    other = jt.ternary((candidates > 0) & (target == 0), logits, -1e9).max(1)
    chosen = (logits*target).sum(1)
    return (nn.softplus(other-chosen)*region).sum() / jt.maximum(region.sum(), 1.)


def components(output, labels, previous=None, margin=.3, source_anchor=False):
    raw, features = output
    z = vectors(raw)
    ids = jt.arange(z.shape[1]).reshape((1, -1))
    y = labels.reshape((-1, 1))
    truth = (y == ids).float32()
    logp = nn.log_softmax(z, dim=1)
    result = {"ce": -(logp*truth).sum(1).mean()}
    if previous is None:
        return result

    teacher, old_features = previous
    old = vectors(teacher).detach()
    split = old.shape[1]  # includes background
    pred = jt.argmax(old, dim=1)[0].reshape((-1, 1))
    fg, known = y >= split, pred > 0
    ra = (fg & (pred == 0)).reshape((-1,)).float32()
    rb = ((y == 0) & known).reshape((-1,)).float32()
    rc = ((y == 0) & (pred == 0)).reshape((-1,)).float32()
    rd = (fg & known).reshape((-1,)).float32()
    result["ccb"] = boost(z, truth, ((ids == 0) | (ids >= split)).float32(), ra)
    result["ocb"] = boost(z, (pred == ids).float32(), (ids < split).float32(), rb)
    result["bgp"] = boost(z, (ids == 0).float32(), (ids > 0).float32(), rc)
    result["pgfr"] = prototype_loss(features, old_features, truth, rd, margin, source_anchor)

    # Match CL_area's mean over all voxels and old channels, zeroing conflicts.
    merged = jt.concat([logp[:, :1], logp[:, split:]], dim=1)
    peak = merged.max(1, keepdims=True)
    bg = peak + jt.log(jt.exp(merged-peak).sum(1, keepdims=True))
    student = jt.concat([bg, logp[:, 1:split]], dim=1)
    kd = -(nn.softmax(old, dim=1)*student).mean(1)
    result["kd"] = (kd*(1-rd)).mean()
    return result


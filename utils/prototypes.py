"""Batch prototypes for classes with current supervision (paper Eq. 6)."""
import jittor as jt


def normalize(x):
    return x / jt.sqrt((x*x).sum(1, keepdims=True) + 1e-12)


def vectors(x):
    return x.transpose((0, 2, 3, 4, 1)).reshape((-1, x.shape[1]))


def prototype_loss(features, teacher, truth, conflict, margin, source_anchor=False):
    cur, old = vectors(features), vectors(teacher).detach()
    counts = truth.sum(0).reshape((-1, 1))
    prototypes = jt.matmul(truth.transpose((1, 0)), cur) / jt.maximum(counts, 1.)
    target = normalize(jt.matmul(truth, prototypes))
    cur, old = normalize(cur), normalize(old)
    anchor = old if source_anchor else cur
    positive = jt.sqrt(((anchor-target)**2).sum(1) + 1e-12)
    negative = jt.sqrt(((cur-old)**2).sum(1) + 1e-12)
    cost = jt.maximum(positive-negative+margin, 0.)
    return (cost*conflict).sum() / jt.maximum(conflict.sum(), 1.)


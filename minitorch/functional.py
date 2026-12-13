import numpy as np

from .tensor import Tensor


def log_softmax(x, axis=-1):
    """log(softmax(x)), numerically stable via the log-sum-exp trick."""
    # Subtract the max per row as a CONSTANT (plain Tensor, no gradient needed):
    # softmax is unchanged by shifting, so this does not change the result.
    shift = Tensor(x.data.max(axis=axis, keepdims=True))
    shifted = x - shift
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def softmax(x, axis=-1):
    return log_softmax(x, axis).exp()


def one_hot(targets, num_classes):
    """[2, 0] -> [[0, 0, 1], [1, 0, 0]]"""
    targets = np.asarray(targets, dtype=np.int64)
    out = np.zeros((len(targets), num_classes))
    out[np.arange(len(targets)), targets] = 1.0
    return out


def cross_entropy(logits, targets):
    """Mean cross-entropy between logits (N, C) and integer labels (N,)."""
    n, c = logits.data.shape
    log_probs = log_softmax(logits, axis=1)
    return -(log_probs * one_hot(targets, c)).sum() / n


def mse_loss(pred, target):
    """Mean squared error."""
    return ((pred - target) ** 2).mean()
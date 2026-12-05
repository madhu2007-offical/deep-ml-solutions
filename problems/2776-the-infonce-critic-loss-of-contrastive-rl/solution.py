import numpy as np


def infonce_critic_loss(F):
    """Return (loss, per_row) for the InfoNCE critic loss of a square matrix of critic values."""
    arr = np.asarray(F, dtype=np.float64)

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[0] != arr.shape[1]:
        raise ValueError("F must be a non-empty square 2D matrix.")

    # Row-wise max for numerical stability (prevents overflow/underflow for large |F_ij|)
    row_max = np.max(arr, axis=1, keepdims=True)
    logsumexp = row_max[:, 0] + np.log(np.sum(np.exp(arr - row_max), axis=1))

    # per_row_i = log(sum_j exp(F_ij)) - F_ii
    per_row = logsumexp - np.diag(arr)
    loss = float(np.sum(per_row))

    return loss, per_row
import numpy as np


def tile_image(image, tile_size, max_tiles):
    """
    Tile an image into (n_tiles, T, T, C) with an aspect-ratio preserving canvas.

    Args:
        image: array-like of shape (H, W, C)
        tile_size: int, side length T of each square tile
        max_tiles: int, maximum allowed n_h * n_w

    Returns:
        Nested list of shape (n_h*n_w, T, T, C).
    """
    img = np.asarray(image)
    H, W, C = img.shape
    T = tile_size
    target_ratio = H / W

    # 1. Find optimal (n_h, n_w) within max_tiles budget
    best_key = None
    best_nh, best_nw = 1, 1

    for n_h in range(1, max_tiles + 1):
        for n_w in range(1, (max_tiles // n_h) + 1):
            ratio_err = abs((n_h / n_w) - target_ratio)
            total_tiles = n_h * n_w
            key = (ratio_err, total_tiles, n_h)
            if best_key is None or key < best_key:
                best_key = key
                best_nh, best_nw = n_h, n_w

    # 2. Nearest-neighbor resize to (best_nh * T, best_nw * T, C)
    new_H = best_nh * T
    new_W = best_nw * T

    row_idx = np.clip((np.arange(new_H) * H) // new_H, 0, H - 1)
    col_idx = np.clip((np.arange(new_W) * W) // new_W, 0, W - 1)

    canvas = img[row_idx[:, None], col_idx[None, :], :]

    # 3. Split into non-overlapping (T, T, C) tiles in row-major order
    tiles = (
        canvas.reshape(best_nh, T, best_nw, T, C)
        .transpose(0, 2, 1, 3, 4)
        .reshape(best_nh * best_nw, T, T, C)
    )

    # 4. Return as nested Python list
    return tiles.tolist()
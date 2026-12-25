import numpy as np


def slerp(q0, q1, t):
    # q0, q1: lists of 4 numbers [w, x, y, z]
    # t: float in [0, 1]
    # return: list of 4 floats
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)

    # Normalize inputs to unit quaternions
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)

    dot = float(np.dot(q0, q1))

    # Take the shortest path on the 4D hypersphere
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    # Clamp dot product to avoid numerical issues with arccos
    dot = np.clip(dot, -1.0, 1.0)

    # If the quaternions are very close, use linear interpolation (NLERP)
    # to avoid division by zero when sin(theta) ~ 0
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        result = result / np.linalg.norm(result)
        return result.tolist()

    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)

    theta = theta_0 * t
    sin_theta = np.sin(theta)

    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0

    result = s0 * q0 + s1 * q1
    result = result / np.linalg.norm(result)
    return result.tolist()
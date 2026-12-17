import ctypes
import os
import subprocess
import tempfile
import numpy as np


def _row_major_strides(shape):
    """Compute explicit row-major element strides for a given shape."""
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def render_reduce(shape, axes, op="sum", name="reduce"):
    """Render a C reduction kernel over the specified axes."""
    shape = tuple(shape)
    axes_set = set(axes)
    reduce_axes = [a for a in axes]
    kept_axes = [i for i in range(len(shape)) if i not in axes_set]
    kept_shape = tuple(shape[i] for i in kept_axes)

    in_strides = _row_major_strides(shape)
    out_strides = _row_major_strides(kept_shape)

    flat_in = (
        " + ".join(f"r{k} * {in_strides[k]}" for k in range(len(shape)))
        if shape
        else "0"
    )
    flat_out = (
        " + ".join(
            f"r{axis} * {out_strides[idx]}" for idx, axis in enumerate(kept_axes)
        )
        if kept_axes
        else "0"
    )

    if op == "sum":
        init_expr = "0.0f"
        update_expr = f"acc = acc + in[{flat_in}];"
    elif op == "max":
        init_expr = "-INFINITY"
        update_expr = f"acc = fmaxf(acc, in[{flat_in}]);"
    else:
        raise ValueError(f"Unsupported op: {op!r}")

    lines = [f"void {name}(float* restrict out, const float* restrict in) {{"]
    indent = 1

    # Output loops over kept axes in order
    for axis in kept_axes:
        pad = "  " * indent
        lines.append(f"{pad}for (int r{axis} = 0; r{axis} < {shape[axis]}; r{axis}++) {{")
        indent += 1

    # Accumulator reset once per output element
    lines.append(f"{'  ' * indent}float acc = {init_expr};")

    # Reduction loops over reduced axes in order
    for axis in reduce_axes:
        pad = "  " * indent
        lines.append(f"{pad}for (int r{axis} = 0; r{axis} < {shape[axis]}; r{axis}++) {{")
        indent += 1

    # Innermost accumulation update
    lines.append(f"{'  ' * indent}{update_expr}")

    # Close reduction loops
    for _ in reduce_axes:
        indent -= 1
        lines.append(f"{'  ' * indent}}}")

    # Write accumulated result to output
    lines.append(f"{'  ' * indent}out[{flat_out}] = acc;")

    # Close output loops
    for _ in kept_axes:
        indent -= 1
        lines.append(f"{'  ' * indent}}}")

    lines.append("}")
    return "\n".join(lines)


def run_reduce(shape, axes, x, op="sum"):
    """Compile and execute the rendered C reduction kernel on float32 array x."""
    shape = tuple(shape)
    axes_set = set(axes)
    kept_shape = tuple(shape[i] for i in range(len(shape)) if i not in axes_set)

    x_buf = np.ascontiguousarray(x, dtype=np.float32)
    out_buf = np.empty(kept_shape, dtype=np.float32)

    code = "#include <math.h>\n\n" + render_reduce(shape, axes, op=op, name="reduce")

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "reduce.c")
        so_path = os.path.join(tmpdir, "libreduce.so")

        with open(src_path, "w") as f:
            f.write(code)

        subprocess.run(
            ["cc", "-O2", "-shared", "-fPIC", "-w", src_path, "-o", so_path, "-lm"],
            check=True,
        )

        lib = ctypes.CDLL(so_path)
        fn = lib.reduce
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = None
        fn(
            out_buf.ctypes.data_as(ctypes.c_void_p),
            x_buf.ctypes.data_as(ctypes.c_void_p),
        )

    return out_buf
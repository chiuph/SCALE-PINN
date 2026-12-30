# SPDX-License-Identifier: MIT
"""Generate the reference solutions used by the SCALE-PINN benchmark notebooks.

Usage (from the repository root)::

    python data_generation/generate_datasets.py           # all cases
    python data_generation/generate_datasets.py ac kdv    # selected cases

Output files (paths relative to the repository root):

    ac/allen_cahn.mat   Allen-Cahn          t (1,201), x (1,512), usol (201,512)
    ks/ks_chaotic.mat   Kuramoto-Sivashinsky t (1,251), x (1,512), usol (251,512)
    kdv/kdv.mat         Korteweg-de Vries   t (1,201), x (1,512), usol (201,512)
    gs/grey_scott.mat   Gray-Scott          t (1,101), x, y (1,200),
                                            usol, vsol (101,200,200), constants

For the 1D cases ``usol[i, j]`` is the solution at ``t[i]`` and ``x[j]``; the
last column repeats the first one (periodicity). For Gray-Scott
``usol[i, j, k]`` is u at ``t[i]``, ``y[j]`` and ``x[k]``.

All problems are periodic in space and are solved with the Fourier
pseudo-spectral ETDRK4 method in ``periodic_etdrk4.py``.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.io import savemat

from periodic_etdrk4 import ETDRK4, derivative_symbol, trig_grid, trig_interp_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]


def _solve_1d(a, b, n, dt, tspan, lin, nonlin_vals, nonlin_coeffs, init):
    solver = ETDRK4(lin, nonlin_vals, nonlin_coeffs, dt, ndim=1, contour_points=64)
    usol = np.array(solver.solve(init(trig_grid(n, a, b)), tspan))
    usol = np.concatenate([usol, usol[:, :1]], axis=1)
    return {"t": tspan[None, :], "x": np.linspace(a, b, n + 1)[None, :], "usol": usol}


def allen_cahn():
    """u_t = 1e-4 u_xx + 5 u - 5 u^3 on [-1, 1], u(0, x) = x^2 cos(pi x)."""
    a, b, n = -1.0, 1.0, 511
    d2 = derivative_symbol(n, 2, b - a)
    return _solve_1d(
        a, b, n, dt=1e-5, tspan=np.linspace(0.0, 1.0, 201),
        lin=5.0 + 1e-4 * d2,
        nonlin_vals=lambda u: -5.0 * u**3,
        nonlin_coeffs=1.0,
        init=lambda x: x**2 * np.cos(np.pi * x),
    )


def kuramoto_sivashinsky():
    """u_t = -(100/16) u u_x - (100/16^2) u_xx - (100/16^4) u_xxxx on [0, 2 pi],
    u(0, x) = cos(x) (1 + sin(x))."""
    a, b, n = 0.0, 2.0 * np.pi, 511
    d1, d2, d4 = (derivative_symbol(n, m, b - a) for m in (1, 2, 4))
    return _solve_1d(
        a, b, n, dt=1e-5, tspan=np.linspace(0.0, 1.0, 251),
        lin=-100.0 / 16**2 * d2 - 100.0 / 16**4 * d4,
        nonlin_vals=lambda u: -100.0 / 16 * 0.5 * u**2,
        nonlin_coeffs=d1,
        init=lambda x: np.cos(x) * (1.0 + np.sin(x)),
    )


def korteweg_de_vries():
    """u_t = -u u_x - 0.022^2 u_xxx on [-1, 1], u(0, x) = cos(pi x)."""
    a, b, n = -1.0, 1.0, 511
    d1, d3 = (derivative_symbol(n, m, b - a) for m in (1, 3))
    return _solve_1d(
        a, b, n, dt=1e-5, tspan=np.linspace(0.0, 1.0, 201),
        lin=-(0.022**2) * d3,
        nonlin_vals=lambda u: -0.5 * u**2,
        nonlin_coeffs=d1,
        init=lambda x: np.cos(np.pi * x),
    )


def gray_scott():
    """u_t = ep1 lap(u) + b1 (1 - u) - c1 u v^2,
    v_t = ep2 lap(v) - b2 v + c2 u v^2 on [-1, 1]^2, with
    u(0) = 1 - exp(-10 ((x + 0.05)^2 + (y + 0.02)^2)),
    v(0) = exp(-10 ((x - 0.05)^2 + (y - 0.02)^2)).

    The coefficients are those of the dimensional model (ep1 = 2e-4,
    ep2 = 1e-4, b1 = 0.04, b2 = 0.1, c1 = c2 = 1) with time rescaled by 1000.
    """
    scale = 1000.0
    ep1, ep2 = 0.0002 * scale, 0.0001 * scale
    b1, c1 = 0.04 * scale, scale
    b2, c2 = 0.1 * scale, scale

    a, b, n = -1.0, 1.0, 200
    d2 = derivative_symbol(n, 2, b - a)
    lap = d2[:, None] + d2[None, :]
    lin = np.stack([ep1 * lap, ep2 * lap])

    def nonlin_vals(w):
        u, v = w[0], w[1]
        uv2 = u * v**2
        return np.stack([b1 * (1.0 - u) - c1 * uv2, -b2 * v + c2 * uv2])

    xg = trig_grid(n, a, b)
    xx, yy = np.meshgrid(xg, xg)
    w0 = np.stack([
        1.0 - np.exp(-10.0 * ((xx + 0.05) ** 2 + (yy + 0.02) ** 2)),
        np.exp(-10.0 * ((xx - 0.05) ** 2 + (yy - 0.02) ** 2)),
    ])
    tspan = np.linspace(0.0, 2000.0 / scale, 101)
    solver = ETDRK4(lin, nonlin_vals, 1.0, dt=1.0 / scale, ndim=2, contour_points=32)
    sols = solver.solve(w0, tspan)

    x_out = np.linspace(a, b, 200)
    p = trig_interp_matrix(n, a, b, x_out)
    usol = np.array([p @ w[0] @ p.T for w in sols])
    vsol = np.array([p @ w[1] @ p.T for w in sols])
    return {
        "b1": b1, "b2": b2, "c1": c1, "c2": c2, "ep1": ep1, "ep2": ep2,
        "usol": usol, "vsol": vsol,
        "t": tspan[None, :], "x": x_out[None, :], "y": x_out[None, :],
    }


CASES = {
    "ac": (allen_cahn, "ac/allen_cahn.mat"),
    "ks": (kuramoto_sivashinsky, "ks/ks_chaotic.mat"),
    "kdv": (korteweg_de_vries, "kdv/kdv.mat"),
    "gs": (gray_scott, "gs/grey_scott.mat"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", metavar="CASE",
                        help=f"any of {', '.join(CASES)} (default: all)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="directory in which the output paths are created")
    args = parser.parse_args()
    unknown = sorted(set(args.cases) - set(CASES))
    if unknown:
        parser.error(f"unknown case(s): {', '.join(unknown)}")

    for name in args.cases or CASES:
        func, rel_path = CASES[name]
        start = time.perf_counter()
        data = func()
        path = args.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        savemat(path, data, do_compression=True)
        shapes = ", ".join(f"{k} {np.shape(v)}" for k, v in data.items() if np.ndim(v) > 1)
        print(f"{name}: wrote {path} ({shapes}) in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()

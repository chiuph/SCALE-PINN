# SPDX-License-Identifier: MIT
"""Fourier pseudo-spectral ETDRK4 solver for stiff PDEs on periodic domains.

Solves u_t = L u + N(u) on [a, b] (1D) or [a, b]^2 (2D) with periodic
boundary conditions, where L is a constant-coefficient linear differential
operator (diagonal in Fourier space) and N is a nonlinear operator that may
include one outer derivative, N(u) = D(f(u)).

The discretisation follows the approach of Chebfun's ``spin``/``spin2``
(H. Montanelli and N. Bootland, "Solving periodic semilinear stiff PDEs in
1D, 2D and 3D with exponential integrators", Math. Comput. Simul. 178 (2020)):

* N equispaced points per direction (the left endpoint is included),
* DFT-based Fourier coefficients and full complex arithmetic during stepping,
* the fourth-order exponential Runge-Kutta scheme ETDRK4 of Cox & Matthews
  (J. Comput. Phys. 176 (2002)), with phi-functions evaluated by the
  contour-integral method of Kassam & Trefethen (SIAM J. Sci. Comput. 26
  (2005)),
* no dealiasing.
"""

from math import factorial

import numpy as np

_I_POWERS = (1.0, 1j, -1.0, -1j)


def trig_grid(n, a, b):
    """Return n equispaced periodic grid points on [a, b), starting at a."""
    s = np.linspace(-np.pi, np.pi, n + 1) / np.pi
    s = 0.5 * (s - s[::-1])[:-1]
    return 0.5 * (b - a) * s + 0.5 * (a + b)


def wavenumbers(n, order=2):
    """Integer wavenumbers in FFT order.

    For even n the Nyquist wavenumber is kept for even derivative orders and
    set to zero for odd orders, so that odd derivatives of real functions
    remain real.
    """
    k = np.fft.fftfreq(n, d=1.0 / n)
    if n % 2 == 0 and order % 2 == 1:
        k[n // 2] = 0.0
    return k


def derivative_symbol(n, order, length):
    """Fourier symbol (ik)^m of d^m/dx^m on a periodic interval of given length.

    The result is real for even orders and complex for odd orders.
    """
    if order == 0:
        return np.ones(n)
    k = wavenumbers(n, order)
    symbol = _I_POWERS[order % 4] * k**order * (2.0 * np.pi / length) ** order
    return symbol.real if order % 2 == 0 else symbol


def _phi(order, z):
    """phi_l(z), with phi_0 = exp and phi_l(z) = (phi_{l-1}(z) - 1/(l-1)!) / z."""
    f = np.exp(z)
    for l in range(1, order + 1):
        f = (f - 1.0 / factorial(l - 1)) / z
    return f


class ETDRK4:
    """ETDRK4 time stepper in Fourier-coefficient space.

    Parameters
    ----------
    lin : ndarray
        Diagonal of the linear operator in FFT order. Its shape is the shape of
        the coefficient array, e.g. (n,) for a scalar 1D problem or
        (nvars, n, n) for a 2D system.
    nonlin_vals : callable
        Value-space part f of the nonlinear term, applied pointwise.
    nonlin_coeffs : ndarray or float
        Coefficient-space multiplier of the nonlinear term (the symbol of the
        outer derivative D, or 1 if there is none).
    dt : float
        Time step.
    ndim : int
        Number of spatial dimensions (the trailing ``ndim`` axes are spatial).
    contour_points : int
        Number of points used for the contour-integral phi-function means.
    """

    def __init__(self, lin, nonlin_vals, nonlin_coeffs, dt, ndim, contour_points):
        self.nonlin_vals = nonlin_vals
        self.nonlin_coeffs = nonlin_coeffs
        self.dt = dt
        self.axes = tuple(range(-ndim, 0))

        real_lin = np.isrealobj(lin)
        j = np.arange(1, contour_points + 1)
        if real_lin:
            # Half circle; the conjugate half is recovered by taking real parts.
            r = np.exp(1j * np.pi * (j - 0.5) / contour_points)
        else:
            r = np.exp(2j * np.pi * (j - 0.5) / contour_points)
        lr = dt * lin[..., None] + r

        phi1 = _phi(1, lr).mean(axis=-1)
        phi2 = _phi(2, lr).mean(axis=-1)
        phi3 = _phi(3, lr).mean(axis=-1)
        psi_half = (0.5 * _phi(1, 0.5 * lr)).mean(axis=-1)
        if real_lin:
            phi1, phi2, phi3, psi_half = (p.real for p in (phi1, phi2, phi3, psi_half))

        a43 = 2.0 * psi_half
        b2 = 2.0 * phi2 - 4.0 * phi3
        b4 = -phi2 + 4.0 * phi3
        self.a21 = dt * psi_half
        self.a32 = dt * psi_half
        self.a41 = dt * (phi1 - a43)
        self.a43 = dt * a43
        self.b1 = dt * (phi1 - b2 - b2 - b4)
        self.b23 = dt * b2
        self.b4 = dt * b4
        self.e_half = np.exp(0.5 * dt * lin)
        self.e_full = np.exp(dt * lin)

    def to_coeffs(self, vals):
        return np.fft.fftn(vals, axes=self.axes)

    def to_vals(self, coeffs):
        return np.fft.ifftn(coeffs, axes=self.axes)

    def nonlinear(self, coeffs):
        return self.nonlin_coeffs * self.to_coeffs(self.nonlin_vals(self.to_vals(coeffs)))

    def step(self, c, nc):
        """Advance coefficients c (with nonlinear term nc = N(c)) by one step."""
        n2 = self.nonlinear(self.e_half * c + self.a21 * nc)
        n3 = self.nonlinear(self.e_half * c + self.a32 * n2)
        n4 = self.nonlinear(self.e_full * c + self.a41 * nc + self.a43 * n3)
        c = self.e_full * c + self.b1 * nc + self.b23 * n2 + self.b23 * n3 + self.b4 * n4
        return c, self.nonlinear(c)

    def solve(self, u0, tspan):
        """Integrate from grid values u0 at t = tspan[0] = 0.

        Returns a list with the grid values at every time in ``tspan``. Each
        output time must be an integer multiple of ``dt``.
        """
        tspan = np.asarray(tspan, dtype=float)
        if tspan[0] != 0.0:
            raise ValueError("tspan must start at 0")
        if np.any(np.abs(np.round(tspan / self.dt) * self.dt - tspan) > 1e-10):
            raise ValueError("every output time must be a multiple of dt")

        c = self.to_coeffs(np.asarray(u0, dtype=complex))
        nc = self.nonlinear(c)
        out = [np.array(u0, dtype=float)]
        pos, it = 1, 0
        while pos < len(tspan):
            c, nc = self.step(c, nc)
            it += 1
            t = it * self.dt
            if abs(t - tspan[pos]) < 1e-10:
                if not np.all(np.isfinite(c)):
                    raise FloatingPointError(f"solution blew up at t = {t}")
                out.append(self._real_values(c))
                pos += 1
        return out

    def _real_values(self, c):
        vals = self.to_vals(c)
        lead = vals.shape[: vals.ndim - len(self.axes)]
        for idx in np.ndindex(*lead):
            v = vals[idx]
            if np.max(np.abs(v.imag)) >= 1e-10 * np.max(np.abs(v)):
                raise ArithmeticError("solution has a significant imaginary part")
        return vals.real.copy()


def trig_interp_matrix(n, a, b, x):
    """Matrix P such that P @ v evaluates, at points x, the trigonometric
    interpolant of samples v taken at ``trig_grid(n, a, b)``.

    For even n the Nyquist mode is represented by a cosine, which makes the
    interpolant real for real data.
    """
    s = 2.0 * (np.asarray(x, dtype=float) - a) / (b - a)
    s_grid = 2.0 * np.arange(n) / n
    theta = np.pi * (s[:, None] - s_grid[None, :])
    p = np.ones_like(theta)
    for k in range(1, (n - 1) // 2 + 1):
        p += 2.0 * np.cos(k * theta)
    if n % 2 == 0:
        sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        p += np.cos(0.5 * n * np.pi * s)[:, None] * sign[None, :]
    return p / n

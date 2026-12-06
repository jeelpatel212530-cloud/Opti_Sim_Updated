"""Curvature, critical points, stability and basins (Layers 2, 8, 9)."""
from __future__ import annotations

import math

import numpy as np
import torch

from .surfaces import DTYPE, Surface


def curvature(surface: Surface, x) -> dict:
    """Hessian eigen-decomposition at one point: lambda_1..2, eigenvectors, condition number, eta_max."""
    x = torch.as_tensor(x, dtype=DTYPE).reshape(1, 2)
    H = surface.hess(x)[0]
    w, V = torch.linalg.eigh(H)
    lmax, lmin = float(w[-1]), float(w[0])
    abs_w = w.abs()
    kappa = float(abs_w.max()) / (float(abs_w.min()) + 1e-6)
    return {
        "eigenvalues": w.tolist(), "eigenvectors": V.T.tolist(),  # row i = eigenvector of eigenvalue i
        "lambda_min": lmin, "lambda_max": lmax, "condition_number": kappa,
        "eta_max": (2.0 / lmax) if lmax > 0 else None,
        "grad_norm": float(surface.grad(x).norm()),
    }


def classify_hessian(w: np.ndarray, tol: float) -> str:
    if np.any(np.abs(w) < tol):
        return "plateau"
    if np.all(w > 0):
        return "minimum"
    if np.all(w < 0):
        return "maximum"
    return "saddle"


def find_critical_points(surface: Surface, grid: int = 16, iters: int = 80, gtol: float = 1e-6,
                         merge_tol: float | None = None) -> list[dict]:
    """Multi-start damped Newton on a grid x grid lattice; classify by Hessian signature."""
    xmin, xmax, ymin, ymax = surface.domain
    xs = torch.linspace(xmin, xmax, grid, dtype=DTYPE)
    ys = torch.linspace(ymin, ymax, grid, dtype=DTYPE)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    P = torch.stack([X, Y], -1).reshape(-1, 2)
    cap = 0.2 * surface.extent()
    eye = torch.eye(2, dtype=DTYPE)
    for _ in range(iters):
        g, H = surface.grad(P), surface.hess(P)
        gnorm = g.norm(dim=-1, keepdim=True)
        # Mild adaptive damping stabilizes singular Hessians while preserving quadratic convergence near roots
        mu = (1e-10 + 1e-7 * gnorm.clamp(max=1.0)).unsqueeze(-1)
        try:
            step = torch.linalg.solve(H + mu * eye, g.unsqueeze(-1)).squeeze(-1)
        except Exception:
            step = torch.linalg.pinv(H) @ g.unsqueeze(-1)
            step = step.squeeze(-1)
        step = torch.nan_to_num(step, nan=0.0, posinf=0.0, neginf=0.0)
        nrm = step.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        P = P - step * torch.clamp(cap / nrm, max=1.0)
    g = surface.grad(P).norm(dim=-1)
    margin_x, margin_y = 0.02 * (xmax - xmin), 0.02 * (ymax - ymin)
    inside = (P[:, 0] > xmin - margin_x) & (P[:, 0] < xmax + margin_x) & (P[:, 1] > ymin - margin_y) & (P[:, 1] < ymax + margin_y)
    ok = (g < gtol) & inside & torch.isfinite(P).all(-1)
    pts = P[ok].numpy()
    gnorms = g[ok].numpy()
    # Sort by ascending gradient norm so the sharpest root survives deduplication
    order = np.argsort(gnorms)
    pts = pts[order]
    merge_tol = merge_tol or 1e-3 * surface.extent()
    unique: list[np.ndarray] = []
    for p in pts:
        if not any(np.linalg.norm(p - q) < merge_tol for q in unique):
            unique.append(p)
    out = []
    for p in unique:
        t = torch.as_tensor(p, dtype=DTYPE).reshape(1, 2)
        w = torch.linalg.eigvalsh(surface.hess(t)[0]).numpy()
        out.append({"x": float(p[0]), "y": float(p[1]), "value": float(surface.U(t)),
                    "type": classify_hessian(w, 1e-6), "eigenvalues": w.tolist()})
    out.sort(key=lambda c: (c["value"], c["x"]))
    return out


def stability(surface: Surface, x, lr: float | None = None) -> dict:
    c = curvature(surface, x)
    c["lr"] = lr
    c["sgd_stable"] = None if (lr is None or c["eta_max"] is None) else bool(lr < c["eta_max"])
    return c


def lyapunov_ftle(surface: Surface, x0, lr: float = 0.05, steps: int = 200) -> dict:
    """Finite-time Lyapunov exponent spectrum of x_{k+1} = x_k - lr*grad U(x_k)
    computed via Benettin QR renormalization to prevent float64 overflow/underflow."""
    x = torch.as_tensor(x0, dtype=DTYPE).reshape(1, 2)
    Q = torch.eye(2, dtype=DTYPE)
    eye = torch.eye(2, dtype=DTYPE)
    lyap_sum = torch.zeros(2, dtype=DTYPE)
    for k in range(1, steps + 1):
        H = surface.hess(x)[0]
        M = (eye - lr * H) @ Q
        if not torch.isfinite(M).all():
            return {"ftle": float("inf"), "spectrum": [float("inf"), float("inf")], "steps": k, "final": None}
        Q, R = torch.linalg.qr(M)
        diag = torch.diag(R).abs().clamp_min(1e-300)
        lyap_sum = lyap_sum + torch.log(diag)
        x = x - lr * surface.grad(x)
        if not torch.isfinite(x).all():
            return {"ftle": float("inf"), "spectrum": [float("inf"), float("inf")], "steps": k, "final": None}
    spec = sorted((lyap_sum / steps).tolist(), reverse=True)
    return {"ftle": float(spec[0]), "spectrum": [float(v) for v in spec], "steps": steps, "final": x[0].tolist()}


def basin_map(surface: Surface, res: int = 64, lr: float = 0.05, steps: int = 400,
              critical: list[dict] | None = None) -> dict:
    """Colour every start pixel (x0, y0) by the minimum gradient descent converges to (-1 = none/diverged)."""
    crit = critical if critical is not None else find_critical_points(surface)
    minima = [c for c in crit if c["type"] == "minimum"]
    xmin, xmax, ymin, ymax = surface.domain
    xs = torch.linspace(xmin, xmax, res, dtype=DTYPE)
    ys = torch.linspace(ymin, ymax, res, dtype=DTYPE)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    P = torch.stack([X, Y], -1).reshape(-1, 2)
    bound = 50 * surface.extent()
    alive = torch.ones(P.shape[0], dtype=torch.bool)
    for _ in range(steps):
        Pn = P - lr * surface.grad(P)
        bad = ~torch.isfinite(Pn).all(-1) | (Pn.abs().amax(-1) > bound)
        alive &= ~bad
        P = torch.where(bad.unsqueeze(-1), P, Pn)
    labels = np.full(P.shape[0], -1, dtype=np.int8)
    if minima:
        M = torch.tensor([[m["x"], m["y"]] for m in minima], dtype=DTYPE)
        d = torch.cdist(P, M)
        dmin, idx = d.min(-1)
        hit = alive & (dmin < 0.05 * surface.extent())
        labels[hit.numpy()] = idx[hit].numpy().astype(np.int8)
    return {"res": res, "labels": labels.reshape(res, res), "minima": minima, "lr": lr}

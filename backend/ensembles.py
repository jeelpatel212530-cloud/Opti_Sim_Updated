"""Vectorised particle ensembles, KDE, binary frames and multi-seed statistics (Layers 7, 10)."""
from __future__ import annotations

import struct

import numpy as np
import torch
from scipy import stats

from .solvers import Simulator
from .surfaces import DTYPE, Surface

MAGIC = b"OSIM"


def kde_grid(surface: Surface, x: torch.Tensor, res: int = 64, bandwidth: float | None = None) -> torch.Tensor:
    """2D Gaussian KDE evaluated on a res x res lattice: histogram + separable Gaussian blur."""
    xmin, xmax, ymin, ymax = surface.domain
    ok = torch.isfinite(x).all(-1)
    x = x[ok]
    ix = ((x[:, 0] - xmin) / (xmax - xmin) * res).long()
    iy = ((x[:, 1] - ymin) / (ymax - ymin) * res).long()
    inb = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
    hist = torch.zeros(res * res, dtype=DTYPE)
    hist.index_add_(0, (iy[inb] * res + ix[inb]), torch.ones(int(inb.sum()), dtype=DTYPE))
    hist = hist.reshape(1, 1, res, res)
    n = max(int(x.shape[0]), 2)
    bw = bandwidth if bandwidth is not None else max(0.8, 1.06 * n ** (-0.2) * res * 0.05)  # Silverman-like, in cells
    half = int(3 * bw) + 1
    k = torch.exp(-0.5 * (torch.arange(-half, half + 1, dtype=DTYPE) / bw) ** 2)
    k = (k / k.sum())
    out = torch.nn.functional.conv2d(hist, k.reshape(1, 1, 1, -1), padding=(0, half))
    out = torch.nn.functional.conv2d(out, k.reshape(1, 1, -1, 1), padding=(half, 0))
    out = out.reshape(res, res)
    return (out / out.max().clamp_min(1e-12)).to(torch.float32)


def pack_frame(step: int, sim_x: torch.Tensor, loss: torch.Tensor, gnorm: torch.Tensor) -> bytes:
    """Binary WS frame: 16-byte header (magic, step u32, n u32, reserved u32) then float32 [x, y, loss, |g|] * n."""
    n = sim_x.shape[0]
    body = torch.stack([sim_x[:, 0], sim_x[:, 1], loss, gnorm], -1).to(torch.float32).contiguous().numpy().astype("<f4")
    return MAGIC + struct.pack("<III", step & 0xFFFFFFFF, n, 0) + body.tobytes()


def unpack_frame(buf: bytes) -> dict:
    assert buf[:4] == MAGIC
    step, n, _ = struct.unpack("<III", buf[4:16])
    arr = np.frombuffer(buf, dtype="<f4", offset=16).reshape(n, 4)
    return {"step": step, "n": n, "x": arr[:, 0], "y": arr[:, 1], "loss": arr[:, 2], "gnorm": arr[:, 3]}


def run_multiseed(surface: Surface, algorithm: str, hp: dict | None, integrator: str, n_seeds: int,
                  steps: int, base_seed: int = 0, record_every: int = 1) -> dict:
    """N independent seeds advanced as one batch. Returns mean +/- 95% CI (Student t) of the loss curve.
    Seed i starts at a point drawn from its own Generator(base_seed + i), so a single seed is reproducible."""
    if not 1 <= n_seeds <= 200:
        raise ValueError("seeds must be in [1, 200]")
    starts = []
    for i in range(n_seeds):
        g = torch.Generator().manual_seed(base_seed + i)
        starts.append(surface.random_points(1, g)[0])
    sim = Simulator(surface, algorithm, hp, integrator, n=n_seeds, seed=base_seed, x0=torch.stack(starts))
    steps_rec, losses, traj = [0], [sim.U().numpy().copy()], [sim.x.numpy().copy()]
    for k in range(1, steps + 1):
        sim.advance(1)
        if k % record_every == 0 or k == steps:
            steps_rec.append(k); losses.append(sim.U().numpy().copy()); traj.append(sim.x.numpy().copy())
    L = np.stack(losses)                       # (T, N)
    L = np.nan_to_num(L, nan=np.nanmax(L[np.isfinite(L)]) if np.isfinite(L).any() else 0.0, posinf=1e12)
    mean = L.mean(1)
    if n_seeds > 1:
        tcrit = stats.t.ppf(0.975, n_seeds - 1)
        ci = tcrit * L.std(1, ddof=1) / np.sqrt(n_seeds)
    else:
        ci = np.zeros_like(mean)
    return {
        "steps": steps_rec, "mean": mean.tolist(), "ci95": ci.tolist(),
        "final_loss": L[-1].tolist(), "trajectories": np.stack(traj),  # (T, N, 2)
        "start": np.stack([s.numpy() for s in starts]).tolist(), "sim": sim,
        "diverged": sim.diverged,
    }

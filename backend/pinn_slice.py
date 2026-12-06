"""PyTorch MLP / PINN training and filter-normalised 2D loss slices (Layer 3).

    theta(alpha, beta) = theta* + alpha * delta + beta * eta
with random directions rescaled filter-by-filter to the norm of the trained weights
(Li et al., 2018), biases left unperturbed.

Supported tasks:
  - ``harmonic``   : 1D PINN for u'' + 4u = 0, u(0) = 1, u'(0) = 0
  - ``burgers``    : 1D viscous Burgers' PINN u_t + u u_x - (0.01/pi) u_xx = 0
  - ``regression`` : 1D MLP regression on sin(2t) * exp(-0.1 t^2)
"""
from __future__ import annotations

import math

import torch
from torch.func import functional_call, grad, vmap

DT = torch.float64
TASKS = ("harmonic", "burgers", "regression")


class MLP(torch.nn.Module):
    def __init__(self, hidden: int = 16, in_dim: int = 1):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def _task(task: str):
    """Return (in_dim, needs_grad_for_eval, loss_fn(params, model) -> scalar, description)."""
    if task == "harmonic":  # PINN: u'' + w^2 u = 0, u(0)=1, u'(0)=0  (exact solution cos(w t))
        w = 2.0
        t = torch.linspace(0, math.pi, 48, dtype=DT).reshape(-1, 1)

        def loss(params, model):
            u = lambda tt: functional_call(model, params, (tt.reshape(1, 1),)).squeeze()
            du = grad(u)
            d2u = grad(lambda tt: du(tt))
            res = vmap(lambda tt: d2u(tt) + w * w * u(tt))(t.squeeze(-1))
            t0 = torch.zeros((), dtype=DT)
            return (res ** 2).mean() + (u(t0) - 1.0) ** 2 + du(t0) ** 2

        return 1, True, loss, "PINN harmonic oscillator u''+4u=0"

    if task == "burgers":  # 1D viscous Burgers' PDE on x in [-1, 1], t in [0, 1]
        nu = 0.01 / math.pi
        xs = torch.linspace(-1.0, 1.0, 10, dtype=DT)
        ts = torch.linspace(0.05, 1.0, 8, dtype=DT)
        gx, gt = torch.meshgrid(xs, ts, indexing="ij")
        xt_int = torch.stack([gx.reshape(-1), gt.reshape(-1)], -1)  # (80, 2)
        x_ic = torch.linspace(-1.0, 1.0, 24, dtype=DT)
        xt_ic = torch.stack([x_ic, torch.zeros_like(x_ic)], -1)
        u_ic = -torch.sin(math.pi * x_ic)
        t_bc = torch.linspace(0.0, 1.0, 16, dtype=DT)
        xt_bc = torch.cat([
            torch.stack([-torch.ones_like(t_bc), t_bc], -1),
            torch.stack([torch.ones_like(t_bc), t_bc], -1),
        ], dim=0)

        def loss(params, model):
            def u_scalar(x_s, t_s):
                inp = torch.stack([x_s, t_s]).reshape(1, 2)
                return functional_call(model, params, (inp,)).squeeze()

            du_dx = grad(u_scalar, argnums=0)
            du_dt = grad(u_scalar, argnums=1)
            d2u_dx2 = grad(lambda x_s, t_s: du_dx(x_s, t_s), argnums=0)

            def pde_res(pt):
                xs_, ts_ = pt[0], pt[1]
                u_v = u_scalar(xs_, ts_)
                return du_dt(xs_, ts_) + u_v * du_dx(xs_, ts_) - nu * d2u_dx2(xs_, ts_)

            res = vmap(pde_res)(xt_int)
            pred_ic = functional_call(model, params, (xt_ic,)).squeeze(-1)
            pred_bc = functional_call(model, params, (xt_bc,)).squeeze(-1)
            return (res ** 2).mean() + ((pred_ic - u_ic) ** 2).mean() + (pred_bc ** 2).mean()

        return 2, True, loss, "PINN 1D Burgers' u_t + u*u_x = (0.01/pi)u_xx"

    if task == "regression":
        t = torch.linspace(-3, 3, 96, dtype=DT).reshape(-1, 1)
        y = torch.sin(2 * t) * torch.exp(-0.1 * t ** 2)

        def loss(params, model):
            return ((functional_call(model, params, (t,)) - y) ** 2).mean()

        return 1, False, loss, "MLP regression sin(2t)exp(-t^2/10)"

    raise ValueError(f"task must be one of {TASKS}")


def filter_normalized_direction(params: dict, gen: torch.Generator) -> dict:
    d = {}
    for k, p in params.items():
        r = torch.randn(p.shape, generator=gen, dtype=DT)
        if p.dim() < 2:          # biases: no perturbation
            d[k] = torch.zeros_like(p)
            continue
        # one "filter" = one output row
        rn = r.norm(dim=1, keepdim=True).clamp_min(1e-12)
        pn = p.norm(dim=1, keepdim=True)
        d[k] = r / rn * pn
    return d


def loss_slice(task: str = "harmonic", hidden: int = 16, train_steps: int = 1500, grid: int = 25,
               radius: float = 1.0, seed: int = 0) -> dict:
    if grid < 3 or grid > 61:
        raise ValueError("grid must be in [3, 61]")
    in_dim, needs_grad, loss_fn, desc = _task(task)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    model = MLP(hidden, in_dim=in_dim).to(DT)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(train_steps):
        opt.zero_grad()
        cur = dict(model.named_parameters())
        l = loss_fn(cur, model)
        l.backward()
        opt.step()
    star = {k: v.detach().clone() for k, v in model.named_parameters()}
    final = float(loss_fn(star, model).detach())
    d1, d2 = filter_normalized_direction(star, gen), filter_normalized_direction(star, gen)
    axis = torch.linspace(-radius, radius, grid, dtype=DT)
    out = torch.zeros(grid, grid, dtype=DT)
    ctx = torch.enable_grad() if needs_grad else torch.no_grad()
    with ctx:
        for i, b in enumerate(axis):
            for j, a in enumerate(axis):
                p = {k: star[k] + a * d1[k] + b * d2[k] for k in star}
                out[i, j] = loss_fn(p, model).detach()
    return {"task": task, "description": desc, "grid": out, "radius": radius, "final_loss": final,
            "n_params": sum(v.numel() for v in star.values())}

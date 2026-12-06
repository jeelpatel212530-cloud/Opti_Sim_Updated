"""Optimizers, integrators and stochastic samplers (Layers 4-6) on top of exact autodiff.

Everything is vectorised over a batch of particles: positions have shape (B, 2).
``Simulator`` is the single stateful object used by the WebSocket streamer, the
multi-seed runner and the checkpoint system.
"""
from __future__ import annotations

import base64
import math

import numpy as np
import torch
from scipy.optimize import line_search

from .surfaces import DTYPE, Surface

OPTIMIZERS = ["sgd", "momentum", "adam", "rmsprop", "lion", "lbfgs", "newton", "sfn"]
BALL = ["ball"]
SAMPLERS = ["sgld", "sghmc", "hmc", "baoab"]
INTEGRATORS = ["euler", "symplectic_euler", "rk4", "verlet", "rk45"]
ALGORITHMS = OPTIMIZERS + BALL + SAMPLERS

DEFAULTS = {
    "sgd": {"lr": 0.05},
    "momentum": {"lr": 0.02, "beta": 0.9},
    "adam": {"lr": 0.05, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
    "rmsprop": {"lr": 0.02, "rho": 0.9, "eps": 1e-8},
    "lion": {"lr": 0.01, "beta1": 0.9, "beta2": 0.99},
    "lbfgs": {"history": 10, "max_step": 2.0},
    "newton": {"lr": 1.0, "damping": 1e-8},
    "sfn": {"lr": 1.0, "damping": 1e-3},
    "ball": {"dt": 0.05, "gamma": 0.5, "rtol": 1e-6, "atol": 1e-8},
    "sgld": {"lr": 0.02, "temperature": 0.05, "decay_gamma": 0.55, "decay_b": 200.0},
    "sghmc": {"lr": 0.02, "friction": 0.1, "temperature": 0.05},
    "hmc": {"eps": 0.1, "leapfrog": 10, "temperature": 0.1},
    "baoab": {"dt": 0.05, "gamma": 1.0, "temperature": 0.1},
}

# Dormand-Prince 5(4) tableau
_C = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1]
_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_B5 = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0]
_B4 = [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]


def _validate_hp_value(key: str, val: float) -> float:
    v = float(val)
    if not math.isfinite(v):
        raise ValueError(f"Hyperparameter '{key}' must be finite.")
    if key in ("lr", "dt", "eps", "max_step", "decay_b", "rtol", "atol") and v <= 0:
        raise ValueError(f"Hyperparameter '{key}' must be > 0.")
    if key in ("damping", "temperature", "gamma", "decay_gamma") and v < 0:
        raise ValueError(f"Hyperparameter '{key}' must be >= 0.")
    if key in ("beta", "beta1", "beta2", "rho") and not (0.0 <= v < 1.0):
        raise ValueError(f"Hyperparameter '{key}' must be in [0, 1).")
    if key == "friction" and not (0.0 <= v <= 1.0):
        raise ValueError("Hyperparameter 'friction' must be in [0, 1].")
    if key in ("leapfrog", "history") and v < 1:
        raise ValueError(f"Hyperparameter '{key}' must be >= 1.")
    return v


def _t2b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.detach().cpu().numpy().astype("<f8").tobytes()).decode()


def _b642t(s: str, shape) -> torch.Tensor:
    arr = np.frombuffer(base64.b64decode(s), dtype="<f8").copy()
    return torch.from_numpy(arr).reshape(shape).to(DTYPE)


class Simulator:
    """Stateful batch simulator. ``advance(k)`` performs k steps."""

    def __init__(self, surface: Surface, algorithm: str = "adam", hp: dict | None = None,
                 integrator: str = "rk4", n: int = 1, seed: int = 0, x0=None):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from {ALGORITHMS}.")
        if integrator not in INTEGRATORS:
            raise ValueError(f"Unknown integrator '{integrator}'. Choose from {INTEGRATORS}.")
        if not 1 <= n <= 10_000:
            raise ValueError("particle count must be in [1, 10000]")
        if algorithm == "lbfgs" and n > 64:
            raise ValueError("L-BFGS runs per-particle line searches; use at most 64 particles.")
        self.S, self.alg, self.integrator = surface, algorithm, integrator
        self.hp = dict(DEFAULTS[algorithm])
        if hp:
            self.set_hyperparams(hp)
        self.seed, self.n, self.k = int(seed), int(n), 0
        self.gen = torch.Generator().manual_seed(self.seed)
        if x0 is None:
            x0 = surface.random_points(n, self.gen)
        self.x = torch.as_tensor(x0, dtype=DTYPE).reshape(n, 2).clone()
        z = torch.zeros_like(self.x)
        self.v, self.m, self.s = z.clone(), z.clone(), z.clone()
        self.lr_scale = torch.ones(n, dtype=DTYPE)
        self.diverged = 0
        self.rejected = 0
        self.accept_rate = 1.0
        self.h_adapt = float(self.hp.get("dt", 0.05))
        self.lbfgs_hist = [{"s": [], "y": []} for _ in range(n)] if algorithm == "lbfgs" else None
        self.bound = 50.0 * surface.extent()

    def set_hyperparams(self, updates: dict):
        for k, v in updates.items():
            if k in self.hp:
                self.hp[k] = _validate_hp_value(k, v)

    # ------------------------------------------------------------------ helpers
    def _g(self, x):
        return self.S.grad(x)

    def U(self, x=None):
        return self.S.U(self.x if x is None else x)

    def grad_norm(self):
        return self._g(self.x).norm(dim=-1)

    # ------------------------------------------------------------------ stepping
    def advance(self, steps: int = 1):
        for _ in range(int(steps)):
            self._step_guarded()

    def _step_guarded(self):
        prev = (self.x.clone(), self.v.clone(), self.m.clone(), self.s.clone())
        self._step()
        self.k += 1
        bad = ~torch.isfinite(self.x).all(-1) | (self.x.abs().amax(-1) > self.bound)
        if self.alg not in SAMPLERS:
            bad |= ~torch.isfinite(self.U())
        if bad.any():  # divergence rollback: restore previous state and halve the step size
            nb = int(bad.sum())
            self.diverged += nb
            for cur, old in zip((self.x, self.v, self.m, self.s), prev):
                cur[bad] = old[bad]
            self.lr_scale[bad] *= 0.5

    def _randn(self):
        return torch.randn(self.x.shape, generator=self.gen, dtype=DTYPE)

    def _step(self):
        a, hp, k = self.alg, self.hp, self.k + 1
        ls = self.lr_scale.unsqueeze(-1)
        if a == "sgd":
            self.x = self.x - hp["lr"] * ls * self._g(self.x)
        elif a == "momentum":
            self.v = hp["beta"] * self.v + self._g(self.x)
            self.x = self.x - hp["lr"] * ls * self.v
        elif a == "adam":
            g = self._g(self.x)
            self.m = hp["beta1"] * self.m + (1 - hp["beta1"]) * g
            self.s = hp["beta2"] * self.s + (1 - hp["beta2"]) * g * g
            mh, sh = self.m / (1 - hp["beta1"] ** k), self.s / (1 - hp["beta2"] ** k)
            self.x = self.x - hp["lr"] * ls * mh / (sh.sqrt() + hp["eps"])
        elif a == "rmsprop":
            g = self._g(self.x)
            self.s = hp["rho"] * self.s + (1 - hp["rho"]) * g * g
            self.x = self.x - hp["lr"] * ls * g / (self.s.sqrt() + hp["eps"])
        elif a == "lion":
            g = self._g(self.x)
            upd = torch.sign(hp["beta1"] * self.m + (1 - hp["beta1"]) * g)
            self.x = self.x - hp["lr"] * ls * upd
            self.m = hp["beta2"] * self.m + (1 - hp["beta2"]) * g
        elif a in ("newton", "sfn"):
            self._newton(sfn=(a == "sfn"))
        elif a == "lbfgs":
            self._lbfgs()
        elif a == "ball":
            self._ball()
        elif a == "sgld":
            eta = hp["lr"] * (1 + k / hp["decay_b"]) ** (-hp["decay_gamma"]) * ls  # Robbins-Monro decay
            self.x = self.x - eta * self._g(self.x) + torch.sqrt(2 * eta * hp["temperature"]) * self._randn()
        elif a == "sghmc":
            eta, al, T = hp["lr"] * ls, hp["friction"], hp["temperature"]
            self.v = (1 - al) * self.v - eta * self._g(self.x) + torch.sqrt(2 * al * eta * T) * self._randn()
            self.x = self.x + self.v
        elif a == "hmc":
            self._hmc()
        elif a == "baoab":
            self._baoab()

    # ---- second-order methods ---------------------------------------------------------
    def _newton(self, sfn: bool):
        g, H = self._g(self.x), self.S.hess(self.x)
        lam = self.hp["damping"]
        eye = torch.eye(2, dtype=DTYPE)
        if sfn:  # saddle-free: |H| via absolute eigenvalues -> repelled from saddles
            w, V = torch.linalg.eigh(H)
            inv = 1.0 / (w.abs() + lam)
            step = torch.einsum("bij,bj,bkj,bk->bi", V, inv, V, g)
        else:
            try:
                step = torch.linalg.solve(H + lam * eye, g.unsqueeze(-1)).squeeze(-1)
            except Exception:
                step = torch.linalg.pinv(H) @ g.unsqueeze(-1)
                step = step.squeeze(-1)
        step = torch.nan_to_num(step)
        norm = step.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cap = 0.25 * self.S.extent()  # trust-region style cap
        step = step * torch.clamp(cap / norm, max=1.0)
        self.x = self.x - self.hp["lr"] * self.lr_scale.unsqueeze(-1) * step

    def _lbfgs(self):
        S = self.S
        f = lambda z: float(S.U(torch.as_tensor(z, dtype=DTYPE).reshape(1, 2)))
        fp = lambda z: S.grad(torch.as_tensor(z, dtype=DTYPE).reshape(1, 2)).reshape(2).numpy()
        m = int(self.hp["history"])
        new_x = self.x.clone()
        for i in range(self.n):
            xk = self.x[i].numpy().copy()
            gk = fp(xk)
            if not np.isfinite(gk).all() or np.linalg.norm(gk) < 1e-12:
                continue
            hist = self.lbfgs_hist[i]
            q, alphas = gk.copy(), []
            for s_, y_ in reversed(list(zip(hist["s"], hist["y"]))):
                ys = float(np.dot(y_, s_))
                if abs(ys) < 1e-16:
                    continue
                rho = 1.0 / ys
                al = rho * float(np.dot(s_, q))
                alphas.append((al, rho, s_, y_))
                q = q - al * y_
            if hist["s"]:
                s_, y_ = hist["s"][-1], hist["y"][-1]
                yy = float(np.dot(y_, y_))
                if yy > 1e-16:
                    q = q * (float(np.dot(s_, y_)) / yy)
            else:
                q = q / max(np.linalg.norm(gk), 1.0)
            for al, rho, s_, y_ in reversed(alphas):
                b = rho * float(np.dot(y_, q))
                q = q + s_ * (al - b)
            p = -q
            if float(np.dot(p, gk)) >= 0:
                p = -gk
            res = line_search(f, fp, xk, p, gfk=gk, old_fval=f(xk), c1=1e-4, c2=0.9, maxiter=25)  # strong Wolfe
            alpha = res[0]
            if alpha is None:
                alpha = 1e-3 / max(np.linalg.norm(p), 1e-12)
                hist["s"].clear(); hist["y"].clear()
            max_step = self.hp["max_step"] * float(self.lr_scale[i])
            alpha = min(alpha, max_step / max(np.linalg.norm(p), 1e-12))
            xn = xk + alpha * p
            s_, y_ = xn - xk, fp(xn) - gk
            if float(np.dot(s_, y_)) > 1e-12 and float(np.dot(y_, y_)) > 1e-16:
                hist["s"].append(s_); hist["y"].append(y_)
                if len(hist["s"]) > m:
                    hist["s"].pop(0); hist["y"].pop(0)
            new_x[i] = torch.as_tensor(xn, dtype=DTYPE)
        self.x = new_x

    # ---- Hamiltonian ball dynamics: x'' = -grad U - gamma v ---------------------------
    def _acc(self, x, v):
        return -self._g(x) - self.hp["gamma"] * v

    def _ball(self):
        dt = self.hp["dt"] * self.lr_scale.unsqueeze(-1)
        x, v, it = self.x, self.v, self.integrator
        if it == "euler":
            a = self._acc(x, v)
            self.x, self.v = x + dt * v, v + dt * a
        elif it == "symplectic_euler":
            v2 = v + dt * self._acc(x, v)
            self.x, self.v = x + dt * v2, v2
        elif it == "verlet":  # velocity Verlet / leapfrog (kick-drift-kick)
            g = self.hp["gamma"]
            vh = v + 0.5 * dt * self._acc(x, v)
            x2 = x + dt * vh
            v2 = (vh + 0.5 * dt * (-self._g(x2))) / (1 + 0.5 * dt * g)
            self.x, self.v = x2, v2
        elif it == "rk4":
            f = lambda xx, vv: (vv, self._acc(xx, vv))
            k1 = f(x, v)
            k2 = f(x + 0.5 * dt * k1[0], v + 0.5 * dt * k1[1])
            k3 = f(x + 0.5 * dt * k2[0], v + 0.5 * dt * k2[1])
            k4 = f(x + dt * k3[0], v + dt * k3[1])
            self.x = x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            self.v = v + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        elif it == "rk45":
            self._rk45(float(self.hp["dt"] * float(self.lr_scale.min())))

    def _rk45(self, T: float):
        """Adaptive Dormand-Prince over one macro step of length T (global error control across the batch)."""
        y = torch.cat([self.x, self.v], -1)
        f = lambda yy: torch.cat([yy[:, 2:], self._acc(yy[:, :2], yy[:, 2:])], -1)
        rtol, atol = self.hp["rtol"], self.hp["atol"]
        t, h = 0.0, min(self.h_adapt, T)
        for _ in range(200):
            if t >= T - 1e-14:
                break
            h = min(h, T - t)
            ks = []
            for i in range(7):
                yi = y + h * sum((_A[i][j] * ks[j] for j in range(i)), torch.zeros_like(y)) if i else y
                ks.append(f(yi))
            y5 = y + h * sum(b * k for b, k in zip(_B5, ks))
            y4 = y + h * sum(b * k for b, k in zip(_B4, ks))
            sc = atol + rtol * torch.maximum(y.abs(), y5.abs())
            err = float(((y5 - y4).abs() / sc).amax())
            if not math.isfinite(err):
                h *= 0.2
                continue
            if err <= 1.0:
                y, t = y5, t + h
            h *= min(5.0, max(0.2, 0.9 * (err + 1e-16) ** -0.2))
        self.h_adapt = max(h, 1e-6)
        self.x, self.v = y[:, :2], y[:, 2:]

    # ---- MCMC -------------------------------------------------------------------------
    def _hmc(self):
        eps, L, T = self.hp["eps"] * self.lr_scale.unsqueeze(-1), int(self.hp["leapfrog"]), self.hp["temperature"]
        x0 = self.x
        p0 = math.sqrt(T) * self._randn()
        H0 = self.U(x0) + 0.5 * (p0 ** 2).sum(-1)
        x, p = x0.clone(), p0 - 0.5 * eps * self._g(x0)
        for i in range(L):
            x = x + eps * p
            if i < L - 1:
                p = p - eps * self._g(x)
        p = p - 0.5 * eps * self._g(x)
        H1 = self.U(x) + 0.5 * (p ** 2).sum(-1)
        # momentum ~ N(0, T I): acceptance uses delta Hamiltonian scaled by 1/T
        dH = (H1 - H0) / max(T, 1e-12)
        u = torch.rand(self.n, generator=self.gen, dtype=DTYPE)
        acc = (torch.log(u.clamp_min(1e-300)) < -dH) & torch.isfinite(dH)
        self.x = torch.where(acc.unsqueeze(-1), x, x0)
        self.accept_rate = float(acc.double().mean())
        self.rejected += int((~acc).sum())

    def _baoab(self):
        dt, gam, T = self.hp["dt"] * self.lr_scale.unsqueeze(-1), self.hp["gamma"], self.hp["temperature"]
        c1 = torch.exp(-gam * dt)
        c2 = torch.sqrt(T * (1 - c1 ** 2))
        v = self.v - 0.5 * dt * self._g(self.x)       # B
        x = self.x + 0.5 * dt * v                      # A
        v = c1 * v + c2 * self._randn()                # O
        x = x + 0.5 * dt * v                           # A
        v = v - 0.5 * dt * self._g(x)                  # B
        self.x, self.v = x, v

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict:
        """JSON-serialisable checkpoint: optimizer state + RNG state => exact resume."""
        sd = {
            "version": 1, "algorithm": self.alg, "integrator": self.integrator, "hp": self.hp,
            "seed": self.seed, "n": self.n, "k": self.k,
            "x": _t2b64(self.x), "v": _t2b64(self.v), "m": _t2b64(self.m), "s": _t2b64(self.s),
            "lr_scale": _t2b64(self.lr_scale), "h_adapt": self.h_adapt, "diverged": self.diverged,
            "accept_rate": self.accept_rate, "rejected": self.rejected,
            "rng": base64.b64encode(self.gen.get_state().numpy().tobytes()).decode(),
        }
        if self.lbfgs_hist is not None:
            sd["lbfgs"] = [{"s": [a.tolist() for a in h["s"]], "y": [a.tolist() for a in h["y"]]} for h in self.lbfgs_hist]
        return sd

    @classmethod
    def from_state_dict(cls, surface: Surface, sd: dict) -> "Simulator":
        sim = cls(surface, sd["algorithm"], sd["hp"], sd["integrator"], sd["n"], sd["seed"])
        n = sd["n"]
        sim.x, sim.v = _b642t(sd["x"], (n, 2)), _b642t(sd["v"], (n, 2))
        sim.m, sim.s = _b642t(sd["m"], (n, 2)), _b642t(sd["s"], (n, 2))
        sim.lr_scale = _b642t(sd["lr_scale"], (n,))
        sim.k, sim.h_adapt, sim.diverged = int(sd["k"]), float(sd["h_adapt"]), int(sd["diverged"])
        sim.accept_rate = float(sd.get("accept_rate", 1.0))
        sim.rejected = int(sd.get("rejected", 0))
        sim.gen.set_state(torch.from_numpy(np.frombuffer(base64.b64decode(sd["rng"]), dtype=np.uint8).copy()))
        if "lbfgs" in sd:
            sim.lbfgs_hist = [{"s": [np.array(a) for a in h["s"]], "y": [np.array(a) for a in h["y"]]} for h in sd["lbfgs"]]
        return sim

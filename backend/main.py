"""FastAPI gateway: REST + /ws/simulate. Run with:  uvicorn backend.main:app --reload"""
from __future__ import annotations

import asyncio
import math
import os
import platform
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import scipy
import sympy
import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from . import __version__, analysis, ensembles, pinn_slice
from .db import CriticalPointRow, Database, Experiment, Run, TelemetryFrame
from .solvers import ALGORITHMS, DEFAULTS, INTEGRATORS, Simulator
from .surfaces import BUILTINS, FormulaError, b64_f32, b64_i8, get_surface

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
db: Database | None = None
db_error: str | None = None


def _clean_json(obj):
    """Recursively replace non-finite floats (NaN/Inf) with None so JSON responses never fail."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating, np.integer)):
        v = obj.item()
        return v if (not isinstance(v, float) or math.isfinite(v)) else None
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db, db_error
    try:
        db = Database()
        await db.init()
    except Exception as exc:  # keep the simulator usable even if Neon is unreachable
        db, db_error = None, f"{type(exc).__name__}: {exc}"
    try:  # warm up torch.func / SymPy so the first browser request is not slow
        S = get_surface("double_well")
        S.grad(S.random_points(2, torch.Generator().manual_seed(0)))
        S.symbolic()
    except Exception:
        pass
    yield
    if db:
        await db.close()


_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()] or ["*"]
app = FastAPI(title="OptiSim-Lab", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=_cors_origins, allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ schemas
class SurfaceReq(BaseModel):
    surface: str | None = "double_well"
    formula: str | None = None
    domain: list[float] | None = None
    grid: int = Field(128, ge=8, le=512)
    critical_points: bool = True


class ExperimentReq(BaseModel):
    name: str = "experiment"
    surface: str | None = "double_well"
    formula: str | None = None
    domain: list[float] | None = None
    algorithm: str = "adam"
    integrator: str = "rk4"
    hyperparams: dict = {}
    seeds: int = Field(10, ge=1, le=50)
    steps: int = Field(300, ge=1, le=5000)
    seed: int = 0
    persist: bool = True


class BasinReq(BaseModel):
    surface: str | None = "double_well"
    formula: str | None = None
    domain: list[float] | None = None
    res: int = Field(64, ge=8, le=160)
    lr: float = Field(0.05, gt=0)
    steps: int = Field(400, ge=1, le=3000)


class PointReq(BaseModel):
    surface: str | None = "double_well"
    formula: str | None = None
    domain: list[float] | None = None
    x: list[float]
    lr: float | None = Field(None, gt=0)
    steps: int = Field(200, ge=1, le=2000)


class PinnReq(BaseModel):
    task: str = "harmonic"
    hidden: int = Field(16, ge=4, le=64)
    train_steps: int = Field(1200, ge=10, le=5000)
    grid: int = Field(25, ge=3, le=61)
    radius: float = Field(1.0, gt=0, le=5)
    seed: int = 0


def _surface(req) -> "object":
    try:
        return get_surface(req.surface, req.formula, req.domain)
    except FormulaError as exc:
        raise HTTPException(422, str(exc))


def _need_db():
    if db is None:
        raise HTTPException(503, f"Database unavailable: {db_error}")
    return db


def _manifest(extra: dict) -> dict:
    return {"optisim": __version__, "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "sympy": sympy.__version__, "python": platform.python_version(), **extra}


# ------------------------------------------------------------------ REST
@app.get("/api/health")
async def health():
    return {"ok": True, "version": __version__, "torch": torch.__version__,
            "database": None if db is None else ("sqlite" if db.is_sqlite else "postgresql"), "database_error": db_error}


@app.get("/api/surfaces")
async def list_surfaces():
    return {"surfaces": [{"key": k, "label": v[2], "formula": v[0], "domain": list(v[1])} for k, v in BUILTINS.items()],
            "algorithms": ALGORITHMS, "integrators": INTEGRATORS, "defaults": DEFAULTS,
            "pinn_tasks": list(pinn_slice.TASKS)}


@app.post("/api/surface/compile")
async def compile_surface_ep(req: SurfaceReq):
    S = _surface(req)

    def work():
        out = {"formula": S.formula, "domain": list(S.domain), "n": req.grid, **S.symbolic()}
        G = S.grid(req.grid)
        fin = G[torch.isfinite(G)]
        gmin = float(fin.min()) if fin.numel() else 0.0
        gmax = float(fin.max()) if fin.numel() else 1.0
        out.update(min=gmin, max=gmax, grid_f32=b64_f32(torch.nan_to_num(G, nan=gmax, posinf=gmax, neginf=gmin)))
        out["critical_points"] = analysis.find_critical_points(S) if req.critical_points else []
        return _clean_json(out)
    return await asyncio.to_thread(work)


@app.post("/api/analysis/basin")
async def basin_ep(req: BasinReq):
    S = _surface(req)
    r = await asyncio.to_thread(analysis.basin_map, S, req.res, req.lr, req.steps)
    return _clean_json({"res": r["res"], "labels_i8": b64_i8(r["labels"]), "minima": r["minima"], "lr": r["lr"]})


@app.post("/api/analysis/stability")
async def stability_ep(req: PointReq):
    if len(req.x) != 2:
        raise HTTPException(422, "x must be a 2D point [x, y]")
    S = _surface(req)

    def work():
        out = analysis.stability(S, req.x, req.lr)
        out["lyapunov"] = analysis.lyapunov_ftle(S, req.x, req.lr or 0.05, req.steps)
        return _clean_json(out)
    return await asyncio.to_thread(work)


@app.post("/api/pinn/slice")
async def pinn_ep(req: PinnReq):
    try:
        r = await asyncio.to_thread(pinn_slice.loss_slice, req.task, req.hidden, req.train_steps, req.grid, req.radius, req.seed)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    G = r["grid"]
    fin = G[torch.isfinite(G)]
    gmin = float(fin.min()) if fin.numel() else 0.0
    gmax = float(fin.max()) if fin.numel() else 1.0
    return _clean_json({"task": r["task"], "description": r["description"], "n": req.grid, "radius": r["radius"],
                        "final_loss": r["final_loss"], "n_params": r["n_params"], "min": gmin, "max": gmax,
                        "grid_f32": b64_f32(torch.nan_to_num(G, nan=gmax, posinf=gmax, neginf=gmin).to(torch.float32))})


def _frames_from_traj(run_id, traj, S, stride):
    T = traj.shape[0]
    idx = list(range(0, T, stride))
    if idx[-1] != T - 1:
        idx.append(T - 1)
    X = torch.as_tensor(traj[idx], dtype=torch.float64)
    U, G = S.U(X), S.grad(X).norm(dim=-1)
    return [TelemetryFrame(run_id=run_id, step=int(i), pos_x=float(X[a, 0]), pos_y=float(X[a, 1]),
                           loss=float(U[a]), grad_norm=float(G[a])) for a, i in enumerate(idx)]


@app.get("/api/experiments")
async def list_experiments(limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0)):
    items = await _need_db().list_experiments(limit=limit, offset=offset)
    return {"experiments": [
        {
            "id": str(exp.id), "name": exp.name, "surface_formula": exp.surface_formula,
            "surface_type": exp.surface_type, "domain": exp.domain_json.get("domain"),
            "created_at": exp.created_at.isoformat(),
            "runs": [{"id": str(r.id), "seed": r.seed, "optimizer": r.optimizer,
                      "integrator": r.integrator, "has_checkpoint": r.checkpoint is not None} for r in runs],
        }
        for exp, runs in items
    ]}


@app.post("/api/experiments")
async def create_experiment(req: ExperimentReq):
    S = _surface(req)
    if req.algorithm not in ALGORITHMS or req.integrator not in INTEGRATORS:
        raise HTTPException(422, "unknown algorithm or integrator")

    def work():
        r = ensembles.run_multiseed(S, req.algorithm, req.hyperparams, req.integrator, req.seeds, req.steps, req.seed)
        crit = analysis.find_critical_points(S)
        return r, crit
    try:
        r, crit = await asyncio.to_thread(work)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    out = _clean_json({"steps": r["steps"], "mean": r["mean"], "ci95": r["ci95"], "final_loss": r["final_loss"],
                       "start": r["start"], "diverged": r["diverged"], "critical_points": crit})
    if req.persist and db is not None:
        manifest = _clean_json(_manifest({"base_seed": req.seed, "seeds": req.seeds, "steps": req.steps, "algorithm": req.algorithm,
                                          "integrator": req.integrator, "hyperparams": r["sim"].hp, "starts": r["start"]}))
        exp = Experiment(name=req.name, surface_formula=S.formula, surface_type=req.surface or "custom",
                         domain_json={"domain": list(S.domain)}, manifest=manifest)
        runs, frames = [], []
        stride = max(1, len(r["steps"]) // 2000)
        for i in range(req.seeds):
            run = Run(optimizer=req.algorithm, integrator=req.integrator, hyperparams=r["sim"].hp, seed=req.seed + i)
            runs.append(run)
            fr = _frames_from_traj(run.id, r["trajectories"][:, i, :], S, stride)
            for f, step in zip(fr, [r["steps"][min(f.step, len(r["steps"]) - 1)] for f in fr]):
                f.step = int(step)
            frames.extend(fr)
        if runs:
            runs[0].checkpoint = r["sim"].state_dict() if req.seeds == 1 else None
        crits = [CriticalPointRow(experiment_id=exp.id, x=c["x"], y=c["y"], value=c["value"], kind=c["type"]) for c in crit]
        await db.save_experiment(exp, runs, frames, crits)
        out.update(experiment_id=str(exp.id), run_ids=[str(x.id) for x in runs])
    return out


@app.get("/api/experiments/{exp_id}")
async def get_experiment(exp_id: uuid.UUID):
    res = await _need_db().get_experiment(exp_id)
    if res is None:
        raise HTTPException(404, "experiment not found")
    exp, runs, crit = res
    return _clean_json({"id": str(exp.id), "name": exp.name, "surface_formula": exp.surface_formula, "surface_type": exp.surface_type,
                        "domain": exp.domain_json.get("domain"), "manifest": exp.manifest, "created_at": exp.created_at.isoformat(),
                        "runs": [{"id": str(r.id), "seed": r.seed, "optimizer": r.optimizer, "status": r.status} for r in runs],
                        "critical_points": [{"x": c.x, "y": c.y, "value": c.value, "type": c.kind} for c in crit]})


@app.get("/api/runs/{run_id}")
async def get_run(run_id: uuid.UUID):
    res = await _need_db().get_run(run_id)
    if res is None:
        raise HTTPException(404, "run not found")
    run, exp, frames = res
    return _clean_json({"id": str(run.id), "experiment_id": str(run.experiment_id) if run.experiment_id else None,
                        "optimizer": run.optimizer, "integrator": run.integrator, "hyperparams": run.hyperparams, "seed": run.seed,
                        "status": run.status, "checkpoint": run.checkpoint,
                        "surface": None if exp is None else {"formula": exp.surface_formula, "type": exp.surface_type,
                                                             "domain": exp.domain_json.get("domain")},
                        "frames": [{"step": f.step, "x": f.pos_x, "y": f.pos_y, "loss": f.loss, "grad_norm": f.grad_norm,
                                    "cond": f.cond_num} for f in frames]})


# ------------------------------------------------------------------ WebSocket
@app.websocket("/ws/simulate")
async def ws_simulate(ws: WebSocket):
    """Client -> {"type":"start","config":{...}} | step | pause | resume | stop | save | set {hyperparams, fd_error, hessian, steps_per_frame}.
    Server -> binary frames (see ensembles.pack_frame) + JSON "stats" / "info" / "saved" / "done" / "error" messages."""
    await ws.accept()
    inbox: asyncio.Queue = asyncio.Queue()
    state = {"sim": None, "S": None, "cfg": {}, "paused": False, "rec": [], "frame": 0}

    async def reader():
        try:
            while True:
                inbox.put_nowait(await ws.receive_json())
        except (WebSocketDisconnect, RuntimeError):
            inbox.put_nowait({"type": "__close"})
        except Exception:
            inbox.put_nowait({"type": "__close"})

    def _init_sim(cfg: dict):
        S = get_surface(cfg.get("surface"), cfg.get("formula"), cfg.get("domain"))
        alg, integ = cfg.get("algorithm", "adam"), cfg.get("integrator", "rk4")
        if cfg.get("checkpoint"):
            sim = Simulator.from_state_dict(S, cfg["checkpoint"])
        else:
            sim = Simulator(S, alg, cfg.get("hyperparams"), integ, int(cfg.get("particles", 1)),
                            int(cfg.get("seed", 0)), cfg.get("x0"))
        return S, sim

    async def handle(msg) -> bool:
        t = msg.get("type")
        if t == "__close":
            return False
        if t == "start":
            cfg = dict(msg.get("config", {}))
            try:
                S, sim = _init_sim(cfg)
            except (FormulaError, ValueError, KeyError) as exc:
                await ws.send_json({"type": "error", "message": str(exc)})
                return True
            state.update(sim=sim, S=S, cfg=cfg, paused=False, rec=[], frame=0)
            await ws.send_json(_clean_json({"type": "info", "formula": S.formula, "domain": list(S.domain), "hp": sim.hp,
                                            "algorithm": sim.alg, "integrator": sim.integrator, "n": sim.n, "k": sim.k}))
        elif t == "step":
            if state["sim"] is None:
                cfg = dict(msg.get("config", {}))
                cfg.pop("max_steps", None)
                try:
                    S, sim = _init_sim(cfg)
                except (FormulaError, ValueError, KeyError) as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
                    return True
                state.update(sim=sim, S=S, cfg=cfg, paused=True, rec=[], frame=0)
                await ws.send_json(_clean_json({"type": "info", "formula": S.formula, "domain": list(S.domain), "hp": sim.hp,
                                                "algorithm": sim.alg, "integrator": sim.integrator, "n": sim.n, "k": sim.k}))
            else:
                state["paused"] = True
            try:
                frame, stats = await asyncio.to_thread(advance_and_pack, True, 1)
            except Exception as exc:
                await ws.send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                return True
            if stats:
                await ws.send_json(_clean_json(stats))
            await ws.send_bytes(frame)
        elif t == "pause":
            state["paused"] = True
        elif t == "resume":
            state["paused"] = False
        elif t == "stop":
            state.update(sim=None, paused=False)
        elif t == "set" and state["sim"] is not None:
            sim = state["sim"]
            try:
                if msg.get("hyperparams"):
                    sim.set_hyperparams(msg["hyperparams"])
            except ValueError as exc:
                await ws.send_json({"type": "error", "message": str(exc)})
                return True
            for flag in ("fd_error", "hessian"):
                if flag in msg:
                    state["cfg"][flag] = bool(msg[flag])
            if "steps_per_frame" in msg:
                state["cfg"]["steps_per_frame"] = max(1, min(50, int(msg["steps_per_frame"])))
        elif t == "save" and state["sim"] is not None:
            await save_run()
        return True

    async def save_run():
        if db is None:
            await ws.send_json({"type": "error", "message": f"Database unavailable: {db_error}"})
            return
        sim, S = state["sim"], state["S"]
        rec = state["rec"]
        stride = max(1, len(rec) // 2000)
        run = Run(optimizer=sim.alg, integrator=sim.integrator, hyperparams=sim.hp, seed=sim.seed, checkpoint=sim.state_dict())
        exp = Experiment(name=state["cfg"].get("name", "interactive"), surface_formula=S.formula,
                         surface_type=state["cfg"].get("surface") or "custom", domain_json={"domain": list(S.domain)},
                         manifest=_clean_json(_manifest({"particles": sim.n, "steps": sim.k,
                                                         "config": {k: v for k, v in state["cfg"].items() if k != "checkpoint"}})))
        frames = [TelemetryFrame(run_id=run.id, step=r[0], pos_x=r[1], pos_y=r[2], loss=r[3], grad_norm=r[4], cond_num=r[5])
                  for r in rec[::stride]]
        await db.save_experiment(exp, [run], frames)
        await ws.send_json({"type": "saved", "run_id": str(run.id), "experiment_id": str(exp.id)})

    def advance_and_pack(force_stats: bool = False, override_steps: int | None = None):
        sim, S, cfg = state["sim"], state["S"], state["cfg"]
        nsteps = override_steps if override_steps is not None else max(1, int(cfg.get("steps_per_frame", 1)))
        sim.advance(nsteps)
        with torch.no_grad():
            U, gn = sim.U(), sim.grad_norm()
        frame = ensembles.pack_frame(sim.k, sim.x, U, gn)
        state["frame"] += 1
        stats = None
        cond = None
        if force_stats or state["frame"] % max(1, int(cfg.get("stats_every", 6))) == 0 or sim.k == 1:
            fin = torch.isfinite(U)
            fin_g = torch.isfinite(gn)
            stats = {"type": "stats", "step": sim.k,
                     "loss_mean": float(U[fin].mean()) if fin.any() else None,
                     "loss_min": float(U[fin].min()) if fin.any() else None,
                     "gnorm_mean": float(gn[fin_g].mean()) if fin_g.any() else None,
                     "diverged": sim.diverged, "accept_rate": sim.accept_rate if sim.alg == "hmc" else None,
                     "lr_scale_min": float(sim.lr_scale.min())}
            if cfg.get("hessian", True):
                c = analysis.curvature(S, sim.x[0])
                cond = c["condition_number"]
                stats["curvature"] = c
                if "lr" in sim.hp:
                    stats["sgd_stable"] = None if c["eta_max"] is None else bool(sim.hp["lr"] < c["eta_max"])
            if cfg.get("fd_error"):
                stats["fd_error"] = float((sim.S.fd_grad(sim.x) - sim.S.grad(sim.x)).norm(dim=-1).max())
            if sim.n >= int(cfg.get("kde_min", 64)):
                stats["kde"] = {"res": 64, "f32": b64_f32(ensembles.kde_grid(S, sim.x, 64))}
        state["rec"].append((sim.k, float(sim.x[0, 0]), float(sim.x[0, 1]), float(U[0]), float(gn[0]), cond))
        if len(state["rec"]) > 20000:
            state["rec"] = state["rec"][::2]
        return frame, stats

    rtask = asyncio.create_task(reader())
    fps = 60.0
    try:
        alive = True
        while alive:
            idle = state["sim"] is None or state["paused"]
            if idle:
                alive = await handle(await inbox.get())
                continue
            while not inbox.empty() and alive:
                alive = await handle(inbox.get_nowait())
            if not alive or state["sim"] is None or state["paused"]:
                continue
            t0 = time.perf_counter()
            try:
                frame, stats = await asyncio.to_thread(advance_and_pack)
            except Exception as exc:
                await ws.send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                state["paused"] = True
                continue
            if stats:
                await ws.send_json(_clean_json(stats))
            await ws.send_bytes(frame)
            max_steps = int(state["cfg"].get("max_steps", 0))
            if max_steps and state["sim"].k >= max_steps:
                await ws.send_json({"type": "done", "step": state["sim"].k})
                state["paused"] = True
            await asyncio.sleep(max(0.0, 1 / fps - (time.perf_counter() - t0)))
    except WebSocketDisconnect:
        pass
    finally:
        rtask.cancel()


# ------------------------------------------------------------------ frontend
if FRONTEND.exists():
    @app.get("/")
    async def index():
        return FileResponse(FRONTEND / "index.html")
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

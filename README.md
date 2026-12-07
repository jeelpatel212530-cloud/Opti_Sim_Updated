<div align="center">

# 🔬 OptiSim-Lab v3.1

**Physics-Informed ML & Dynamical-Systems Optimization Workbench**

<p>
  <a href="https://sites.google.com/view/optisim-lab/home">
    <img src="https://img.shields.io/badge/Live%20Site-Google%20Sites-4285F4?style=for-the-badge&logo=google&logoColor=white" alt="Live Site">
  </a>
  <a href="https://opti-sim-updated.onrender.com">
    <img src="https://img.shields.io/badge/Live%20App-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Live App">
  </a>
  <a href="https://github.com/jeelpatel212530-cloud/Opti_Sim_updated">
    <img src="https://img.shields.io/badge/Backend-FastAPI%20%2B%20PyTorch%20%2B%20SymPy-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="Backend">
  </a>
</p>

| 🌐 Project Website | 🚀 Live Interactive App (Full Screen) | 📦 Repository |
| :---: | :---: | :---: |
| [Open Site](https://sites.google.com/view/optisim-lab/home) | [Launch App](https://opti-sim-updated.onrender.com) | [View Source](https://github.com/jeelpatel212530-cloud/Opti_Sim_updated) |

<sub><i>Hosted on Render's free tier — first load may take ~30–60s to wake after 15 minutes of inactivity.</i></sub>

</div>


## Overview

OptiSim-Lab upgrades a zero-backend 2D finite-difference HTML5 Canvas sandbox (`v2.4`) into a full-stack research-grade optimization and dynamical-systems workbench. A **60 fps 2D Canvas + Three.js WebGL 3D** frontend streams real-time particle trajectories, Hessian curvature spectra, and density overlays from an asynchronous **FastAPI + PyTorch + SymPy + SQLModel** backend.

Without `DATABASE_URL`, experiments are stored in a local SQLite database (`optisim.db`). With a Neon Serverless PostgreSQL connection string (`postgresql://...?sslmode=require`), `.env` loads automatically via `python-dotenv` using `asyncpg`, `JSONB`, and timezone-aware `TIMESTAMPTZ` columns. If the backend is unreachable, the frontend automatically falls back to its built-in offline JavaScript engine (finite differences, SGD / Momentum / Adam / RK4 ball / SGLD).

## 12-Layer Architecture & Capabilities

| Layer | Capability | Implementation |
| --- | --- | --- |
| **1. Gradient Mathematics** | Exact reverse-mode autodiff & FD comparison | PyTorch `torch.func.grad` / autodiff Jacobians & Hessians, plus live finite-difference error toggle (`h = 1e-5`) |
| **2. Curvature Analysis** | Live Hessian spectrum & ellipses | `torch.linalg.eigh(H)` eigenvalues (`λ_min`, `λ_max`), condition number `κ`, and principal axes |
| **3. Potential Surfaces** | Built-in, custom symbolic & neural slices | AST-safe SymPy compiler (`sympy.lambdify(..., modules=['torch'])`) + PyTorch MLP & PINN 2D weight-space slices (`harmonic`, `burgers`, `regression`) |
| **4. Optimization Algorithms** | First-order, adaptive & second-order | SGD, Momentum, Adam, RMSprop, Lion, L-BFGS (Wolfe line search), Exact Newton, Saddle-Free Newton (SFN) |
| **5. Numerical Integration** | Symplectic & adaptive ODE solvers | Symplectic Euler, RK4, Velocity Verlet / Leapfrog, Adaptive Dormand-Prince RK45 |
| **6. Stochastic Sampling** | Thermodynamic MCMC & Langevin dynamics | SGLD, SGHMC, Metropolis-adjusted HMC, BAOAB Langevin splitting |
| **7. Particle Ensembles** | Vectorized batched trajectories & density | Batched particle ensembles streamed via compact binary WebSocket frames + 2D Kernel Density Estimation (KDE) |
| **8. Critical Point Detection** | Automated stationary-point classification | Multi-start Newton root-finder classifying local minima, maxima, saddle points, and flat plateaus |
| **9. Stability Analysis** | Chaos, step-size bounds & attractors | Benettin QR finite-time Lyapunov exponents (FTLE), SGD stability limit (`η < 2 / λ_max`), rollback scaling, and Basin of Attraction maps |
| **10. Experiment Management** | Reproducible multi-seed runs | Multi-seed runner (`N = 1..50`) with mean ± 95% CI bands, optimizer/RNG checkpoints, and reproducibility manifests |
| **11. Telemetry & Storage** | Persistent run history & export | SQLModel + `asyncpg` (Neon PostgreSQL) / `aiosqlite` (local SQLite), run history browser, shareable run IDs, and CSV export |
| **12. Visualization** | Dual 2D / 3D interactive workbench | 2D HTML5 Canvas contours + Three.js WebGL 3D surfaces, eigenvector ellipses, KDE clouds, and 3D critical-point markers |

## What's New in v3.1

- **Neon PostgreSQL & `.env` fixes:** `Experiment.created_at` uses `TIMESTAMPTZ` (`DateTime(timezone=True)`), `.env` loads automatically on startup, and non-finite floats (`NaN`/`Inf`) are sanitized before JSON serialization or DB writes.
- **Hardened SymPy/Torch compiler:** Explicit PyTorch function map across SymPy versions, AST recursion/exponent DoS guards, domain-aware smoke testing, and guarded symbolic simplification.
- **Numerical & solver upgrades:** Benettin QR renormalization for overflow-free FTLE spectra, corrected Hessian condition number at local maxima, deduplicated HMC potential evaluations, rollback scaling in RK45 and L-BFGS, hyperparameter validation, and full HMC checkpoint restoration.
- **1D Burgers' PINN + Run History + CSV Export:** Added `burgers` alongside `harmonic` and `regression` in `/api/pinn/slice`, `GET /api/experiments` for browsing saved runs, and one-click CSV telemetry export.
- **UI & WebGL fixes:** Click-to-place starting points propagate to `/ws/simulate`, clean server-side `{"type":"step"}` stepping, live `fd_error` / `hessian` / `steps_per_frame` toggles, shifted log + linear convergence plots, and Three.js material disposal with 3D critical-point markers.
- **Leaner Docker image:** CPU-only PyTorch wheels, non-root `appuser`.

## Project Structure

```text
OptiSim_Lab/
├── backend/
│   ├── __init__.py
│   ├── main.py          # FastAPI REST endpoints, WebSocket /ws/simulate, static frontend serving
│   ├── surfaces.py      # Built-in surfaces + AST-safe SymPy-to-PyTorch compiler
│   ├── solvers.py       # Optimizers, symplectic/adaptive integrators, MCMC samplers, checkpoints
│   ├── analysis.py      # Critical points, Hessian curvature, FTLE Lyapunov, basin of attraction
│   ├── ensembles.py     # Batched particle ensembles, binary frame packing, 2D KDE
│   ├── pinn_slice.py    # 2D filter-normalized loss slices for harmonic, Burgers', and regression tasks
│   └── db.py            # SQLModel async persistence (Neon PostgreSQL / local SQLite)
├── frontend/
│   └── index.html       # 60 fps 2D Canvas + Three.js WebGL 3D interface + offline JS fallback
├── tests/
│   ├── conftest.py
│   └── test_core.py
├── Dockerfile
├── requirements.txt
├── run.sh
└── .env.example
```

## Quick Start (Local Development)

```bash
git clone [https://github.com/jeelpatel212530-cloud/Opti_Sim_updated.git](https://github.com/jeelpatel212530-cloud/Opti_Sim_updated.git)
cd Opti_Sim_updated

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # Optional: add your Neon PostgreSQL DATABASE_URL
uvicorn backend.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser. To run the test suite:

```bash
python -m pytest -q tests
```

## Deployment (Docker & Render)

### Run locally with Docker
```bash
docker build -t optisim-lab .
docker run -p 8000:8000 optisim-lab
```

### Deploy on Render
1. Create a **Web Service** connected to `jeelpatel212530-cloud/Opti_Sim_updated` (`main` branch).
2. Select **Docker** as the runtime (auto-detects `/Dockerfile` and binds to `${PORT}`).
3. *(Optional)* Add `DATABASE_URL` in **Environment Variables** for persistent Neon PostgreSQL storage, or leave empty to use SQLite. `CORS_ORIGINS` defaults to `*`.

## API & WebSocket Reference

### REST Endpoints
- `GET  /api/health` — Backend status, version, PyTorch version, and active database (`sqlite` or `postgresql`)
- `GET  /api/surfaces` — Built-in surfaces, algorithms, integrators, default hyperparameters, and PINN tasks
- `POST /api/surface/compile` — `{formula | surface, domain?, grid, critical_points?}` → base64 Float32 elevation grid, symbolic `∇U`, and classified critical points
- `POST /api/analysis/basin` — Basin of attraction label grid and discovered minima
- `POST /api/analysis/stability` — Hessian curvature spectrum, SGD stability bound, and FTLE Lyapunov exponent
- `POST /api/pinn/slice` — `{task: "harmonic" | "burgers" | "regression", hidden, train_steps, grid, radius, seed}` → 2D loss-landscape projection
- `GET  /api/experiments?limit=25` · `POST /api/experiments` · `GET /api/experiments/{id}` · `GET /api/runs/{id}` — Multi-seed experiment execution, history, and replay hydration

### WebSocket (`WS /ws/simulate`)
- **Client messages:** `start` | `step` | `pause` | `resume` | `stop` | `set` | `save`
- **Server messages:** JSON `info` / `stats` / `saved` / `done` / `error` packets plus little-endian binary trajectory frames:
  - Header: `"OSIM"` + `u32 step` + `u32 n` + `u32 0`
  - Payload: `float32 [x, y, U, |∇U|] × n`

##📸 Screenshots
<img width="1710" height="1068" alt="Screenshot 2026-12-07 at 10 35 10 AM" src="https://github.com/user-attachments/assets/ba489058-9ce0-476a-97fc-24169d97c637" />
<img width="1710" height="1068" alt="Screenshot 2026-12-07 at 10 36 19 AM" src="https://github.com/user-attachments/assets/3a606707-725d-4df4-bbf9-e7454ddea8b1" />
<img width="1710" height="1068" alt="Screenshot 2026-12-07 at 10 41 57 AM" src="https://github.com/user-attachments/assets/535fca9f-a69a-43ac-9f1a-91ccc031d493" />
<img width="1710" height="1068" alt="Screenshot 2026-12-07 at 10 54 00 AM" src="https://github.com/user-attachments/assets/38b64c65-2caf-4df6-9dbc-1b9fd26bb990" />

## ⚡ Hosting Notes & Disclaimer


> [!NOTE]
> **Built on an Absolute Bootstrap Budget**
> OptiSim-Lab is engineered and hosted entirely at zero cost (Render Free Tier + Google Sites).
> - **Cold starts:** The free server sleeps after 15 minutes of inactivity and may take ~30–60s to wake on the first visit.
> - **Resource limits:** Running PyTorch autodiff and Hessian surface compilation within 512 MB RAM can occasionally trigger an `Internal Server Error`—refreshing the page or running locally via **Quick Start** unlocks full, unrestricted performance.

> [!CAUTION]
> **🚨 Simulation-Only Disclaimer**
> OptiSim-Lab is an interactive **simulation and educational visualization tool only**. All trajectories, curvature spectra, and numerical outputs are intended strictly for learning and exploratory analysis—not for production, financial, or safety-critical use.





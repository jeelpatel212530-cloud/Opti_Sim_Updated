# OptiSim-Lab v3.1

Physics-informed ML & dynamical-systems workbench: a 60 fps Canvas/WebGL front-end on top of a
FastAPI + PyTorch + SymPy + Neon PostgreSQL backend (implements and extends the v3.0 upgrade plan).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional: put your Neon URL in DATABASE_URL
uvicorn backend.main:app --reload --port 8000
# open http://localhost:8000
python -m pytest -q tests
```

Without `DATABASE_URL` the lab stores runs in a local `optisim.db` (SQLite). With a Neon URL
(`postgresql://…?sslmode=require`) `.env` is loaded automatically via `python-dotenv`, using
`asyncpg`, `JSONB`, and timezone-aware `TIMESTAMPTZ` columns. If the backend is unreachable, the page
falls back to the offline JS engine (finite differences, SGD / Momentum / Adam / RK4 ball / SGLD).

## What changed in v3.1

* **Neon PostgreSQL & `.env` fixes:** `Experiment.created_at` now uses `TIMESTAMPTZ` (`DateTime(timezone=True)`), `.env` loads automatically on startup, and non-finite floats are sanitized before JSON serialization or DB writes.
* **Hardened SymPy/Torch compiler:** explicit PyTorch function map (works across all SymPy versions), AST recursion/exponent DoS guards, domain-aware smoke testing, and guarded symbolic simplification.
* **Numerical & solver upgrades:** Benettin QR renormalization for overflow-free FTLE spectra, corrected Hessian condition number at local maxima, deduplicated HMC potential evaluations, rollback scaling in RK45 and L-BFGS, hyperparameter range validation, and full HMC checkpoint restoration.
* **1D Burgers' PINN + Run History + CSV Export:** added `burgers` alongside `harmonic` and `regression` in `/api/pinn/slice`, `GET /api/experiments` for browsing saved runs, and one-click CSV telemetry export.
* **UI & WebGL fixes:** click-to-place starting points now propagate to `/ws/simulate`, clean server-side `{"type":"step"}` stepping, live `fd_error`/`hessian`/`steps_per_frame` toggles, shifted log + linear convergence plots for negative potentials, Three.js material disposal + bilinear surface height + 3D critical-point markers.
* **Leaner Docker image:** installs CPU-only PyTorch wheels, runs as non-root `appuser`, and includes a `/api/health` `HEALTHCHECK`.

## API

* `GET  /api/health`, `GET /api/surfaces`
* `POST /api/surface/compile` `{formula|surface, domain?, grid}` → base64 Float32 grid, symbolic ∇U, critical points
* `POST /api/analysis/basin`, `POST /api/analysis/stability`
* `GET  /api/experiments?limit=25` · `POST /api/experiments` · `GET /api/experiments/{id}` · `GET /api/runs/{id}`
* `POST /api/pinn/slice` `{task: "harmonic"|"burgers"|"regression", hidden, train_steps, grid, radius, seed}`
* `WS /ws/simulate` — send `start | step | pause | resume | stop | set | save`.
  Binary frame = `"OSIM"` + u32 step + u32 n + u32 0, then float32 `[x, y, U, |∇U|] × n` (little-endian).

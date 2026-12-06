import base64
import json
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend import analysis, db, ensembles, pinn_slice
from backend.main import app
from backend.solvers import ALGORITHMS, INTEGRATORS, Simulator
from backend.surfaces import FormulaError, get_surface


def test_autodiff_matches_finite_difference():
    S = get_surface("himmelblau")
    X = torch.tensor([[1.0, 2.0], [-2.0, 0.5]], dtype=torch.float64)
    assert torch.allclose(S.grad(X), S.fd_grad(X), atol=1e-6)


@pytest.mark.parametrize("bad", [
    "__import__('os').system('x')", "x.real", "(lambda: 1)()", "foo(x)", "x[0]", "'a'",
    "10**9999999", "(10**6)**(10**6)", "x**25", "x**(y**(x**2))", "(10**6)**(10*1000)",
])
def test_formula_whitelist(bad):
    with pytest.raises(FormulaError):
        get_surface(formula=bad)


def test_caret_functions_and_shifted_domain():
    S = get_surface(formula="sin(x)^2 + exp(-y**2) + sqrt(abs(x*y)+1)")
    assert torch.isfinite(S.U(torch.zeros(1, 2, dtype=torch.float64))).all()
    S_shift = get_surface(formula="log(x - 2) + y**2", domain=(3.0, 6.0, -2.0, 2.0))
    assert torch.isfinite(S_shift.grad(torch.tensor([[4.0, 0.5]], dtype=torch.float64))).all()
    S_const = get_surface(formula="5.0")
    assert torch.allclose(S_const.grad(torch.tensor([[1.0, 2.0]], dtype=torch.float64)), torch.zeros(1, 2, dtype=torch.float64))


@pytest.mark.parametrize("alg", [a for a in ALGORITHMS if a not in ("hmc", "sghmc", "sgld", "baoab", "lion")])
def test_deterministic_algorithms_converge(alg):
    S = get_surface("double_well")
    sim = Simulator(S, alg, n=2, seed=0, x0=torch.tensor([[1.8, 1.2], [-1.5, -1.0]], dtype=torch.float64))
    sim.advance(400)
    assert float(sim.U().max()) < 5e-2


@pytest.mark.parametrize("integ", INTEGRATORS)
def test_ball_integrators_converge(integ):
    S = get_surface("double_well")
    sim = Simulator(S, "ball", integrator=integ, n=2, seed=0, x0=torch.tensor([[1.8, 1.2], [-1.5, -1.0]], dtype=torch.float64))
    sim.advance(300)
    assert float(sim.U().max()) < 5e-2


@pytest.mark.parametrize("sampler", ["sgld", "sghmc", "hmc", "baoab"])
def test_stochastic_samplers_finite(sampler):
    S = get_surface("double_well")
    sim = Simulator(S, sampler, n=16, seed=3)
    sim.advance(30)
    assert torch.isfinite(sim.x).all()


def test_hyperparam_validation():
    S = get_surface("double_well")
    with pytest.raises(ValueError):
        Simulator(S, "sgd", hp={"lr": -0.01})
    with pytest.raises(ValueError):
        Simulator(S, "adam", hp={"beta1": 1.0})
    with pytest.raises(ValueError):
        Simulator(S, "sghmc", hp={"friction": 1.5})


def test_checkpoint_resume_is_exact():
    S = get_surface("himmelblau")
    a = Simulator(S, "hmc", n=8, seed=5); a.advance(15)
    b = Simulator.from_state_dict(S, a.state_dict())
    assert a.accept_rate == b.accept_rate and a.rejected == b.rejected
    a.advance(15); b.advance(15)
    assert torch.equal(a.x, b.x)


def test_critical_points_himmelblau():
    cp = analysis.find_critical_points(get_surface("himmelblau"))
    kinds = [c["type"] for c in cp]
    assert kinds.count("minimum") == 4 and kinds.count("saddle") == 4 and kinds.count("maximum") == 1


def test_stability_bound_and_curvature_at_maximum():
    S = get_surface(formula="5*x**2 + 0.5*y**2", domain=(-1, 1, -1, 1))
    c = analysis.stability(S, [0.2, 0.2], 0.1)
    assert abs(c["eta_max"] - 0.2) < 1e-9 and c["sgd_stable"] is True
    assert analysis.stability(S, [0.2, 0.2], 0.25)["sgd_stable"] is False
    S_max = get_surface(formula="-5*x**2 - 0.5*y**2", domain=(-1, 1, -1, 1))
    assert analysis.curvature(S_max, [0.0, 0.0])["condition_number"] > 9.9


def test_lyapunov_ftle_qr_no_overflow():
    S = get_surface(formula="5*x**2 + 0.5*y**2", domain=(-1, 1, -1, 1))
    r = analysis.lyapunov_ftle(S, [0.5, 0.5], lr=0.05, steps=1000)
    assert np.isfinite(r["ftle"]) and abs(r["ftle"] - np.log(0.95)) < 1e-6
    assert len(r["spectrum"]) == 2 and abs(r["spectrum"][1] - np.log(0.5)) < 1e-6


def test_binary_frame_roundtrip_and_kde():
    S = get_surface("double_well")
    sim = Simulator(S, "sgld", n=1000, seed=1); sim.advance(5)
    f = ensembles.unpack_frame(ensembles.pack_frame(sim.k, sim.x, sim.U(), sim.grad_norm()))
    assert f["n"] == 1000 and f["step"] == 5
    assert ensembles.kde_grid(S, sim.x).shape == (64, 64)


def test_multiseed_ci():
    r = ensembles.run_multiseed(get_surface("double_well"), "sgd", None, "rk4", 12, 50)
    assert len(r["mean"]) == len(r["ci95"]) == 51 and r["ci95"][0] > 0


@pytest.mark.parametrize("task", ["harmonic", "burgers", "regression"])
def test_pinn_slices(task):
    r = pinn_slice.loss_slice(task=task, hidden=8, train_steps=15, grid=5, seed=0)
    assert r["grid"].shape == (5, 5) and torch.isfinite(r["grid"]).all()


def test_neon_url_normalisation_and_timestamptz():
    url, args = db.normalise_url("postgresql://u:p@ep-test.neon.tech/neondb?sslmode=require&channel_binding=require")
    assert url.startswith("postgresql+asyncpg://") and "sslmode" not in url and "channel_binding" not in url
    assert "ssl" in args
    assert db.Experiment.__table__.c.created_at.type.timezone is True


def test_rest_and_ws_and_persistence():
    with TestClient(app) as c:
        assert c.get("/api/health").json()["ok"]
        r = c.post("/api/surface/compile", json={"formula": "0.5*(x**2-1)**2 + 0.5*y**2", "grid": 128})
        assert r.status_code == 200
        j = r.json()
        assert len(base64.b64decode(j["grid_f32"])) == 128 * 128 * 4
        assert sum(p["type"] == "minimum" for p in j["critical_points"]) == 2
        assert c.post("/api/surface/compile", json={"formula": "__import__('os')"}).status_code == 422
        e = c.post("/api/experiments", json={"surface": "double_well", "algorithm": "adam", "seeds": 5, "steps": 60}).json()
        assert "experiment_id" in e and len(e["run_ids"]) == 5
        run = c.get(f"/api/runs/{e['run_ids'][0]}").json()
        assert run["frames"] and run["surface"]["formula"]
        assert c.get(f"/api/experiments/{e['experiment_id']}").json()["manifest"]["seeds"] == 5
        hist = c.get("/api/experiments?limit=5").json()
        assert any(item["id"] == e["experiment_id"] for item in hist["experiments"])
        assert c.post("/api/analysis/basin", json={"surface": "himmelblau", "res": 16}).status_code == 200
        with c.websocket_connect("/ws/simulate") as ws:
            # Verify clean single-step command + live toggle set
            ws.send_json({"type": "step", "config": {"surface": "double_well", "algorithm": "sgd", "particles": 1, "x0": [[1.5, 0.5]]}})
            info = ws.receive_json()
            assert info["type"] == "info"
            st = ws.receive_json()
            assert st["type"] == "stats" and st["step"] == 1
            raw = ws.receive_bytes()
            assert ensembles.unpack_frame(raw)["step"] == 1
            ws.send_json({"type": "set", "fd_error": True})
            ws.send_json({"type": "step"})
            st2 = ws.receive_json()
            assert st2["type"] == "stats" and st2["step"] == 2 and "fd_error" in st2
            ws.receive_bytes()

            # Verify full ensemble streaming + KDE + save
            ws.send_json({"type": "start", "config": {"surface": "himmelblau", "algorithm": "sgld", "particles": 300, "max_steps": 12}})
            got_bin, saw_kde, done = 0, False, False
            while not done:
                m = ws.receive()
                if m.get("bytes"):
                    got_bin += 1
                else:
                    d = json.loads(m["text"])
                    saw_kde |= "kde" in d
                    done = d["type"] == "done"
            assert got_bin >= 12 and saw_kde
            ws.send_json({"type": "save"})
            while True:
                d = ws.receive_json()
                if d["type"] == "saved":
                    break
            assert c.get(f"/api/runs/{d['run_id']}").json()["checkpoint"]["n"] == 300

"""Neon Serverless PostgreSQL persistence via SQLModel + asyncpg (Layers 10-11).
Falls back to a local SQLite file (aiosqlite) when DATABASE_URL is not set, so the lab always works."""
from __future__ import annotations

import math
import os
import ssl
import uuid
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import JSON, Column, DateTime
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import Field, SQLModel, select

JSONType = JSON().with_variant(JSONB(), "postgresql")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_float(v: float | None, default: float | None = 0.0) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else default


class Experiment(SQLModel, table=True):
    __tablename__ = "experiments"
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    name: str = ""
    surface_formula: str = ""
    surface_type: str = "custom"
    domain_json: dict = Field(default_factory=dict, sa_column=Column(JSONType))
    manifest: dict = Field(default_factory=dict, sa_column=Column(JSONType))  # reproducibility manifest
    created_at: datetime = Field(
        default_factory=_now,
        sa_column=Column(DateTime(timezone=True), default=_now, nullable=False),
    )


class Run(SQLModel, table=True):
    __tablename__ = "runs"
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    experiment_id: Optional[uuid.UUID] = Field(default=None, foreign_key="experiments.id")
    optimizer: str = ""
    integrator: str = ""
    hyperparams: dict = Field(default_factory=dict, sa_column=Column(JSONType))
    seed: int = 0
    status: str = "done"
    checkpoint: Optional[dict] = Field(default=None, sa_column=Column(JSONType))


class TelemetryFrame(SQLModel, table=True):
    __tablename__ = "telemetry_frames"
    run_id: uuid.UUID = Field(foreign_key="runs.id", primary_key=True)
    step: int = Field(primary_key=True)
    pos_x: float = 0.0
    pos_y: float = 0.0
    loss: float = 0.0
    grad_norm: float = 0.0
    cond_num: Optional[float] = None


class CriticalPointRow(SQLModel, table=True):
    __tablename__ = "critical_points"
    id: Optional[int] = Field(default=None, primary_key=True)
    experiment_id: uuid.UUID = Field(foreign_key="experiments.id")
    x: float = 0.0
    y: float = 0.0
    value: float = 0.0
    kind: str = ""


def normalise_url(url: str | None) -> tuple[str, dict]:
    """Turn a Neon/Postgres URL into an asyncpg SQLAlchemy URL (+ connect_args for TLS)."""
    if not url:
        return "sqlite+aiosqlite:///./optisim.db", {}
    p = urlparse(url)
    scheme = p.scheme
    if scheme in ("postgres", "postgresql"):
        scheme = "postgresql+asyncpg"
    q = dict(parse_qsl(p.query))
    sslmode = q.pop("sslmode", None)
    q.pop("channel_binding", None)
    connect_args: dict = {}
    if scheme.startswith("postgresql") and sslmode in (None, "require", "verify-full", "verify-ca"):
        connect_args["ssl"] = ssl.create_default_context()
    return urlunparse(p._replace(scheme=scheme, query=urlencode(q))), connect_args


class Database:
    def __init__(self, url: str | None = None):
        self.url, args = normalise_url(url if url is not None else os.getenv("DATABASE_URL"))
        self.is_sqlite = self.url.startswith("sqlite")
        kw = {} if self.is_sqlite else {"pool_pre_ping": True, "pool_size": 5, "max_overflow": 5}
        self.engine = create_async_engine(self.url, connect_args=args, **kw)
        self.session_factory = sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)

    async def init(self):
        async with self.engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)

    async def close(self):
        await self.engine.dispose()

    def session(self) -> AsyncSession:
        return self.session_factory()

    # ---- high-level helpers ----------------------------------------------------------
    async def save_experiment(self, exp: Experiment, runs: list[Run], frames: list[TelemetryFrame],
                              criticals: list[CriticalPointRow] | None = None):
        for f in frames:
            f.pos_x = _safe_float(f.pos_x, 0.0)
            f.pos_y = _safe_float(f.pos_y, 0.0)
            f.loss = _safe_float(f.loss, 0.0)
            f.grad_norm = _safe_float(f.grad_norm, 0.0)
            f.cond_num = _safe_float(f.cond_num, None)
        for c in criticals or []:
            c.x = _safe_float(c.x, 0.0)
            c.y = _safe_float(c.y, 0.0)
            c.value = _safe_float(c.value, 0.0)
        async with self.session() as s:
            s.add(exp)
            await s.flush()
            for r in runs:
                r.experiment_id = exp.id
                s.add(r)
            await s.flush()
            for c in criticals or []:
                c.experiment_id = exp.id
                s.add(c)
            s.add_all(frames)
            await s.commit()

    async def get_run(self, run_id: uuid.UUID):
        async with self.session() as s:
            run = await s.get(Run, run_id)
            if run is None:
                return None
            exp = await s.get(Experiment, run.experiment_id) if run.experiment_id else None
            res = await s.execute(select(TelemetryFrame).where(TelemetryFrame.run_id == run_id).order_by(TelemetryFrame.step))
            frames = res.scalars().all()
            return run, exp, frames

    async def get_experiment(self, exp_id: uuid.UUID):
        async with self.session() as s:
            exp = await s.get(Experiment, exp_id)
            if exp is None:
                return None
            runs = (await s.execute(select(Run).where(Run.experiment_id == exp_id))).scalars().all()
            crit = (await s.execute(select(CriticalPointRow).where(CriticalPointRow.experiment_id == exp_id))).scalars().all()
            return exp, runs, crit

    async def list_experiments(self, limit: int = 25, offset: int = 0):
        async with self.session() as s:
            exps = (
                await s.execute(
                    select(Experiment).order_by(Experiment.created_at.desc()).offset(offset).limit(limit)
                )
            ).scalars().all()
            if not exps:
                return []
            exp_ids = [e.id for e in exps]
            runs = (await s.execute(select(Run).where(Run.experiment_id.in_(exp_ids)))).scalars().all()
            by_exp: dict[uuid.UUID, list[Run]] = {eid: [] for eid in exp_ids}
            for r in runs:
                if r.experiment_id in by_exp:
                    by_exp[r.experiment_id].append(r)
            return [(e, by_exp.get(e.id, [])) for e in exps]

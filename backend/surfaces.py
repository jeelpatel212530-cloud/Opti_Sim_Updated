"""AST-safe SymPy surface compiler (Layer 3) + autodiff surface wrapper (Layers 1-2).

A user formula such as ``0.5*(x**2-1)**2 + 0.5*y**2`` is
  1. validated against a strict AST whitelist (no attributes, subscripts, lambdas, names
     other than x, y, pi, e and whitelisted math functions; bounded depth & exponents),
  2. parsed by SymPy (symbolic gradient / guarded simplification for display),
  3. compiled with an explicit PyTorch function map so that ``torch.func`` can
     differentiate it exactly (grad / hessian / vmap) across all SymPy versions.
"""
from __future__ import annotations

import ast
import base64
import functools
import math
from dataclasses import dataclass

import numpy as np
import sympy as sp
import torch
from torch.func import grad, hessian, vmap

DTYPE = torch.float64
MAX_LEN = 300
MAX_NODES = 250
MAX_DEPTH = 20
MAX_CONST = 1e6
MAX_EXPONENT = 20.0
MAX_POW_DEPTH = 2

ALLOWED_FUNCS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log,
    "sqrt": sp.sqrt, "tanh": sp.tanh, "sinh": sp.sinh, "cosh": sp.cosh,
    "atan": sp.atan, "asin": sp.asin, "acos": sp.acos, "abs": sp.Abs, "Abs": sp.Abs,
}
ALLOWED_CONSTS = {"pi": sp.pi, "e": sp.E}
ALLOWED_VARS = {"x", "y"}
ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Call, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
)

# Explicit PyTorch mapping works on every SymPy version (avoids modules=["torch"] version gaps).
_TORCH_MAP = {
    "sin": torch.sin, "cos": torch.cos, "tan": torch.tan, "exp": torch.exp, "log": torch.log,
    "sqrt": torch.sqrt, "tanh": torch.tanh, "sinh": torch.sinh, "cosh": torch.cosh,
    "atan": torch.atan, "asin": torch.asin, "acos": torch.acos,
    "abs": torch.abs, "Abs": torch.abs, "pi": math.pi, "E": math.e, "e": math.e,
}


class FormulaError(ValueError):
    pass


def _extract_numeric_constant(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _extract_numeric_constant(node.operand)
        if val is not None:
            return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _extract_numeric_constant(node.left), _extract_numeric_constant(node.right)
        if a is not None and b is not None:
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div) and b != 0:
                return a / b
    return None


def validate_formula(formula: str) -> str:
    """Return a cleaned formula or raise FormulaError. Pure AST check, nothing is executed."""
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaError("Formula is empty.")
    formula = formula.strip().replace("^", "**")
    if len(formula) > MAX_LEN:
        raise FormulaError(f"Formula too long (max {MAX_LEN} characters).")
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Syntax error: {exc.msg}") from exc

    count = 0

    def walk(node: ast.AST, depth: int, pow_depth: int):
        nonlocal count
        count += 1
        if count > MAX_NODES:
            raise FormulaError("Formula too complex.")
        if depth > MAX_DEPTH:
            raise FormulaError(f"Formula nesting too deep (max {MAX_DEPTH}).")
        if not isinstance(node, ALLOWED_NODES):
            raise FormulaError(f"Disallowed syntax: {type(node).__name__}")

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise FormulaError("Only numeric constants are allowed.")
            if not math.isfinite(node.value) or abs(node.value) > MAX_CONST:
                raise FormulaError("Constant too large or non-finite.")
        elif isinstance(node, ast.Name):
            if node.id not in ALLOWED_VARS and node.id not in ALLOWED_CONSTS and node.id not in ALLOWED_FUNCS:
                raise FormulaError(f"Unknown name '{node.id}'. Use x, y, pi, e and sin/cos/exp/log/sqrt/tanh/abs...")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                raise FormulaError("Only whitelisted math functions may be called.")
            if node.keywords or len(node.args) != 1:
                raise FormulaError("Functions take exactly one positional argument.")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            next_pow = pow_depth + 1
            if next_pow > MAX_POW_DEPTH:
                raise FormulaError("Nested exponentiation is too deep.")
            if any(isinstance(sub, ast.Pow) for sub in ast.walk(node.right)):
                raise FormulaError("Nested exponentiation in exponent is not allowed.")
            exp_val = _extract_numeric_constant(node.right)
            if exp_val is not None and abs(exp_val) > MAX_EXPONENT:
                raise FormulaError(f"Exponent too large (max |exp| <= {int(MAX_EXPONENT)}).")
            walk(node.left, depth + 1, next_pow)
            walk(node.op, depth + 1, next_pow)
            walk(node.right, depth + 1, next_pow)
            return

        for child in ast.iter_child_nodes(node):
            walk(child, depth + 1, pow_depth)

    walk(tree, 0, 0)
    return formula


@dataclass
class Surface:
    name: str
    formula: str
    domain: tuple  # (xmin, xmax, ymin, ymax)
    expr: sp.Expr
    _fn: callable

    # ---- scalar function on a single point (shape (2,)); transforms compose over it ----
    def _u1(self, xy):
        out = self._fn(xy[0], xy[1])
        return out + 0.0 * (xy[0] + xy[1])

    # ---- batched API: X has shape (..., 2) ----
    def U(self, X):
        X2 = X.reshape(-1, 2)
        return vmap(self._u1)(X2).reshape(X.shape[:-1])

    def grad(self, X):
        X2 = X.reshape(-1, 2)
        return vmap(grad(self._u1))(X2).reshape(X.shape)

    def hess(self, X):
        X2 = X.reshape(-1, 2)
        return vmap(hessian(self._u1))(X2).reshape(*X.shape[:-1], 2, 2)

    def fd_grad(self, X, h: float = 1e-5):
        """Central finite difference gradient (what v2.4 JS did) for the 'Show FD error' mode."""
        ex = torch.tensor([h, 0.0], dtype=X.dtype, device=X.device)
        ey = torch.tensor([0.0, h], dtype=X.dtype, device=X.device)
        gx = (self.U(X + ex) - self.U(X - ex)) / (2 * h)
        gy = (self.U(X + ey) - self.U(X - ey)) / (2 * h)
        return torch.stack([gx, gy], -1)

    def extent(self) -> float:
        xmin, xmax, ymin, ymax = self.domain
        return float(max(xmax - xmin, ymax - ymin))

    def random_points(self, n: int, gen: torch.Generator):
        xmin, xmax, ymin, ymax = self.domain
        u = torch.rand(n, 2, generator=gen, dtype=DTYPE)
        mx, my = 0.1 * (xmax - xmin), 0.1 * (ymax - ymin)
        return torch.stack([xmin + mx + u[:, 0] * (xmax - xmin - 2 * mx),
                            ymin + my + u[:, 1] * (ymax - ymin - 2 * my)], -1)

    def grid_axes(self, n: int):
        xmin, xmax, ymin, ymax = self.domain
        return (torch.linspace(xmin, xmax, n, dtype=DTYPE), torch.linspace(ymin, ymax, n, dtype=DTYPE))

    def grid(self, n: int = 128) -> torch.Tensor:
        """n x n elevation grid, row index = y, column index = x."""
        xs, ys = self.grid_axes(n)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        return self.U(torch.stack([X, Y], -1))

    def symbolic(self) -> dict:
        x, y = sp.symbols("x y")
        gx, gy = sp.diff(self.expr, x), sp.diff(self.expr, y)

        def _fmt(e: sp.Expr) -> str:
            return str(sp.simplify(e)) if e.count_ops() <= 40 else str(e)

        return {"simplified": _fmt(self.expr), "grad": [_fmt(gx), _fmt(gy)]}


@functools.lru_cache(maxsize=64)
def _compile_cached(formula: str, domain: tuple, name: str) -> Surface:
    clean = validate_formula(formula)
    x, y = sp.symbols("x y")
    ns = {"x": x, "y": y, **ALLOWED_FUNCS, **ALLOWED_CONSTS}
    try:
        expr = sp.sympify(clean, locals=ns)
    except Exception as exc:  # sympy parse errors
        raise FormulaError(f"Could not parse formula: {exc}") from exc
    if not isinstance(expr, sp.Expr):
        raise FormulaError("Formula must be a scalar expression of x and y.")
    extra = expr.free_symbols - {x, y}
    if extra:
        raise FormulaError(f"Unknown symbols: {sorted(map(str, extra))}")
    try:
        fn = sp.lambdify((x, y), expr, modules=[_TORCH_MAP])
    except Exception as exc:
        raise FormulaError(f"Could not compile formula: {exc}") from exc
    surf = Surface(name=name, formula=clean, domain=domain, expr=expr, _fn=fn)
    # Domain-aware smoke test (proves evaluation & differentiability inside the requested domain)
    xmin, xmax, ymin, ymax = domain
    px = xmin + 0.57 * (xmax - xmin)
    py = ymin + 0.61 * (ymax - ymin)
    probe = torch.tensor([[px, py]], dtype=DTYPE)
    try:
        if not torch.isfinite(surf.U(probe)).all() or not torch.isfinite(surf.grad(probe)).all():
            raise FormulaError(f"Formula is not finite/differentiable at domain probe ({px:.3g}, {py:.3g}).")
    except FormulaError:
        raise
    except Exception as exc:
        raise FormulaError(f"Formula cannot be evaluated: {exc}") from exc
    return surf


def compile_surface(formula: str, domain=(-3.0, 3.0, -3.0, 3.0), name: str = "custom") -> Surface:
    dom = tuple(float(v) for v in domain)
    if len(dom) != 4 or any(not math.isfinite(v) for v in dom) or dom[0] >= dom[1] or dom[2] >= dom[3]:
        raise FormulaError("domain must be [xmin, xmax, ymin, ymax] with finite values and min < max.")
    return _compile_cached(formula, dom, name)


# Built-ins are plain formulas, compiled through the very same safe path.
BUILTINS = {
    "double_well": ("0.25*(x**2-1)**2 + 0.5*y**2", (-2.5, 2.5, -2.0, 2.0), "Double well"),
    "rosenbrock": ("0.1*((1-x)**2 + 10*(y-x**2)**2)", (-2.0, 2.0, -1.0, 3.0), "Rosenbrock valley"),
    "himmelblau": ("0.05*((x**2+y-11)**2 + (x+y**2-7)**2)", (-5.0, 5.0, -5.0, 5.0), "Himmelblau (4 minima)"),
    "rastrigin": ("0.1*(20 + x**2 + y**2 - 10*(cos(2*pi*x)+cos(2*pi*y)))", (-3.0, 3.0, -3.0, 3.0), "Rastrigin (multimodal)"),
    "saddle": ("0.5*x**2 - 0.5*y**2 + 0.05*y**4", (-4.0, 4.0, -4.0, 4.0), "Saddle + 2 minima"),
}


def get_surface(key: str | None = None, formula: str | None = None, domain=None) -> Surface:
    if formula:
        return compile_surface(formula, domain or (-3.0, 3.0, -3.0, 3.0), "custom")
    if key not in BUILTINS:
        raise FormulaError(f"Unknown built-in surface '{key}'.")
    f, dom, label = BUILTINS[key]
    return compile_surface(f, tuple(domain) if domain else dom, label)


def b64_f32(t: torch.Tensor) -> str:
    arr = t.detach().cpu().numpy().astype("<f4")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def b64_i8(a: np.ndarray) -> str:
    return base64.b64encode(a.astype(np.int8).tobytes()).decode("ascii")

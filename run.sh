#!/usr/bin/env sh
exec uvicorn backend.main:app --reload --port "${PORT:-8000}"

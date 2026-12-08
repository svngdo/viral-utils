-include .env
PORT ?= 8000

.PHONY: dev
dev:
	uv run fastapi dev --entrypoint src.main:app --host localhost --port $(PORT)

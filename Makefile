.PHONY: server test migrate docker-up docker-down install

# ── Server (UI + API) ─────────────────────────────────────────────────────────

server:
	uvicorn ingestion_agent.server.api:app --host 0.0.0.0 --port 8080 --reload

# ── Tests ─────────────────────────────────────────────────────────────────────

test:
	python -m pytest tests/unit/ -v

# ── Migrations ────────────────────────────────────────────────────────────────

migrate:
	python -m ingestion_agent.main migrate

# ── Install ───────────────────────────────────────────────────────────────────

install:
	pip install -e ".[dev,api]"
	python -m spacy download en_core_web_sm

# ── Docker (Postgres only) ────────────────────────────────────────────────────

docker-up:
	docker compose up -d

docker-down:
	docker compose down

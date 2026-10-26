include .env
export

.PHONY: data load up down users indexes verify-security test
data:
	python -I scripts/prepare_data.py data/raw data/processed data/import

# Bulk import with neo4j-admin into an empty database. The server must be stopped.
load:
	docker compose stop neo4j
	docker compose run --rm --no-deps -T \
	  -v $(CURDIR)/data/import:/import:ro --entrypoint neo4j-admin neo4j \
	  database import full neo4j --overwrite-destination --id-type=string \
	  --nodes=Account=/import/accounts.csv --relationships=TRANSFER=/import/transfers.csv \
	  --skip-bad-relationships=false --skip-duplicate-nodes=false
	docker compose up -d neo4j

up:
	docker compose up -d --build neo4j
down:
	docker compose down

users indexes:
	python -I scripts/setup_db.py $@

test:
	python -I -m pytest -q

# ---- application and evaluation
api:
	python -m uvicorn aml.app.api:get_app --factory --host 127.0.0.1 --port 8000
ui:
	python -m streamlit run src/aml/ui/app.py --server.port 8501
mcp:
	python -m aml.mcp_server.server
eval:
	python scripts/run_eval.py --investigators template
eval-llm:
	python scripts/run_eval.py --investigators template,baseline-llm,llm
judge:
	python scripts/run_judge.py
dev-up:
	./scripts/dev_up.sh

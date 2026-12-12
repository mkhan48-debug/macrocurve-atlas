.PHONY: setup data features train evaluate audit live demo app test lint format artifacts clean

setup:
	uv sync --extra dev --extra artifacts

data:
	uv run macrocurve data --source live

features:
	uv run macrocurve features --source live

train:
	uv run macrocurve train --source live

evaluate:
	uv run macrocurve evaluate --source live

audit:
	uv run macrocurve audit --source live

live:
	uv run macrocurve all --source live

demo:
	uv run macrocurve all --source demo

app:
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

artifacts:
	uv run python scripts/generate_artifacts.py

clean:
	uv run macrocurve clean


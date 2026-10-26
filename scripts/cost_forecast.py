"""Write docs/cost_forecast.md. Edit TOKENS / PRICES in src/aml/evaluation/cost_forecast.py (or replace them with measured values) and rerun."""
from pathlib import Path

from aml.evaluation.cost_forecast import render

out = Path(__file__).resolve().parents[1] / "docs" / "cost_forecast.md"
out.write_text(render())
print(out.read_text())

"""Prepare the interactive page in docs/ (served by GitHub Pages).

    python simulation/build_pages.py

The page runs the real package in the browser with Pyodide, so this script
copies src/waterfill/*.py into docs/py/ and exports the data of the 3-stock
example (MSFT, KO, NVDA) to docs/demo_problem.json. Nothing else is needed:
open docs/index.html through any static server, e.g.
    python -m http.server -d docs
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from waterfill import Portfolio  # noqa: E402
from waterfill.data import load_prices  # noqa: E402

FILES = ["__init__.py", "projection.py", "solvers.py", "portfolio.py"]


def main():
    out = ROOT / "docs" / "py" / "waterfill"
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy(ROOT / "src" / "waterfill" / f, out / f)
    # GitHub Pages runs Jekyll by default, which skips files starting with "_"
    # (such as __init__.py). An empty .nojekyll file turns that off.
    (ROOT / "docs" / ".nojekyll").touch()
    names = ("MSFT", "KO", "NVDA")
    p = Portfolio.from_prices(load_prices("2015-01-01", "2019-12-31", names), r0=0.0, kind="returns")
    data = {"names": names, "Q": p.Q.round(8).tolist(), "r": p.r.round(8).tolist(),
            "period": "daily returns 2015-2019, annualized"}
    (ROOT / "docs" / "demo_problem.json").write_text(json.dumps(data, indent=1))
    print("copied", len(FILES), "files to docs/py/waterfill and wrote docs/demo_problem.json")


if __name__ == "__main__":
    main()

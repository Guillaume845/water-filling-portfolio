"""Regenerate every figure, animation and number of the README.

    python experiments/run_all.py

Each script's printed output is saved in experiments/results/<name>.txt.
Takes about 15 minutes on a laptop (the projection benchmark and the
step-size bisection are the slow parts).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEPS = [
    (HERE / "bench_projection.py", "bench_projection"),
    (HERE / "convergence.py", "convergence"),
    (HERE / "penalty.py", "penalty"),
    (HERE / "frontier.py", "frontier"),
    (ROOT / "simulation" / "make_animation.py", "animation"),
    (ROOT / "simulation" / "build_pages.py", "pages"),
]

if __name__ == "__main__":
    (HERE / "results").mkdir(exist_ok=True)
    for script, name in STEPS:
        print(f"running {script.relative_to(ROOT)}")
        out = subprocess.run([sys.executable, str(script)], cwd=script.parent, check=True,
                             capture_output=True, text=True).stdout
        (HERE / "results" / f"{name}.txt").write_text(out)
    print("done: figures/ and experiments/results/ are up to date")

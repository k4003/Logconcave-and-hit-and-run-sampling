"""Run every experiment in order (writes all figures into figures/)."""

import pathlib
import runpy
import sys

HERE = pathlib.Path(__file__).resolve().parent
for script in ["01_rejection_normal.py", "02_logistic_posterior.py",
               "03_hit_and_run.py", "04_lower_bound.py"]:
    print(f"\n=== {script} " + "=" * (60 - len(script)))
    runpy.run_path(str(HERE / script), run_name="__main__")
print("\nAll experiments finished; figures are in figures/.")

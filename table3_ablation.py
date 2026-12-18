"""Table 3. Compare Full and five variants on all six logs."""

from core.ablation_runs import run_ablation

if __name__ == "__main__":
    run_ablation("table3_ablation", __doc__, "all", 0.50)

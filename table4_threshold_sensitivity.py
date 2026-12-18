"""Table 4. Compare the six variants at a lower threshold on Sepsis Cases."""

from core.ablation_runs import run_ablation

if __name__ == "__main__":
    run_ablation("table4_threshold_sensitivity", __doc__, "sepsis", 0.40)

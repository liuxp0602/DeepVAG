# DeepVAG: A Process Discovery Method Integrating Deep Learning and Vickrey Auction Game

This repository accompanies a manuscript being prepared for submission to IEEE. It provides the DeepVAG implementation and scripts for the benchmark, ablation, and supplementary experiments. The experiments use six preprocessed event logs. See [DATA_SOURCES.md](DATA_SOURCES.md) for the original dataset records and terms.

DeepVAG discovers process models by treating candidate-edge selection as a Vickrey auction between a fitness agent and a precision agent. The method uses log-based priors to initialize the candidate graph, REACH alignment to estimate how sampled edges affect model quality, and a graph attention network to generate bids from the current topology.

## Repository contents

Run the scripts in the repository root. The paper numbering below follows the current manuscript.

| File or directory | Contents and purpose |
| --- | --- |
| [`core/`](core/) | DeepVAG, the baseline methods, REACH-based evaluation, and shared experiment and plotting utilities. |
| [`data/`](data/) | Directory for the preprocessed event logs used by the experiment scripts. |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies. |
| [`README.md`](README.md) | Repository guide, dataset mapping, and run commands. |
| [`table1_log_statistics.py`](table1_log_statistics.py) | **Table 1.** Computes case, event, activity, and trace-variant counts from the input logs. |
| [`table2_benchmark.py`](table2_benchmark.py) | **Table 2.** Runs DeepVAG and nine baseline methods. Writes fitness, precision, GEI, F1, total runtime, and soundness to `table2.csv`. |
| [`table3_ablation.py`](table3_ablation.py) | **Table 3.** Runs Full and five ablation variants. Writes summaries of quality, runtime, model size, and soundness to `table3.csv`. |
| [`figure3_quality_comparison.py`](figure3_quality_comparison.py) | **Figure 3.** Compares fitness, precision, GEI, and F1 across six logs. Writes `fig1_main_grouped_bars.eps`. |
| [`figure4_fitness_precision.py`](figure4_fitness_precision.py) | **Figure 4.** Plots the fitness–precision distribution for each log. Writes `fig3_final_quality_comparison.eps`. |
| [`figure5_runtime_quality.py`](figure5_runtime_quality.py) | **Figure 5.** Shows runtime across the six logs and the GEI–runtime trade-off on BPI 2019. Writes `fig2_runtime_scalability.eps`. |
| [`figure6_ablation.py`](figure6_ablation.py) | **Figure 6.** Shows ablation training time, retained edges and quality on BPI 2012, and GEI across the six logs. Writes `fig4_ablation_study.eps`. |
| [`supp1_nogat_neighborhood.py`](supp1_nogat_neighborhood.py) | Compares Full and NoGAT on BPI 2013 under different GAT depths and edge-feature neighborhood sizes. Writes a seed-paired GEI summary to `paired_summary.csv`. |
| [`supp2_noprior_thresholds.py`](supp2_noprior_thresholds.py) | Compares Full and NoPrior on Sepsis Cases at graph-construction thresholds of 0.45, 0.50, and 0.55. Writes a seed-paired GEI summary to `paired_summary.csv`. |

### Implementation modules

| Module | Role |
| --- | --- |
| [`core/benchmark.py`](core/benchmark.py) | Implements the main DeepVAG benchmark, calls the nine baseline methods, and runs the common REACH-based evaluation. |
| [`core/ablation.py`](core/ablation.py) | Implements Full, NoPrior, NoGAT, EdgeParam, NoGame, and FirstPrice, including training and evaluation. |
| [`core/experiment_cli.py`](core/experiment_cli.py) | Defines dataset keys and filenames, shared command-line arguments, output setup, and CSV utilities. |
| [`core/figure_cli.py`](core/figure_cli.py) | Handles the plotting scripts' output directory and dispatches to the selected plotting function. |
| [`core/paper_figures.py`](core/paper_figures.py) | Contains the plotting functions and the numerical inputs for Figures 3–6. |
| [`core/paired_results.py`](core/paired_results.py) | Matches supplementary runs by random seed and summarizes within-seed GEI differences. |
| [`core/__init__.py`](core/__init__.py) | Marks `core/` as a Python package. |

### Input event logs

Each `.txt` file contains one preprocessed trace per line, with whitespace-separated activity labels and an `[EOC]` end-of-case marker. Use the dataset keys below with `--dataset`.

| Event log | Dataset key | File in `data/` |
| --- | --- | --- |
| Sepsis Cases | `sepsis` | `Sepsis Cases-Event Log2.txt` |
| Domestic Declarations | `domestic` | `DomesticDeclarations.txt` |
| BPI Challenge 2012 | `bpi2012` | `BPIC_Challenge_2012.extract.complete.txt` |
| Road Traffic Fine Management Process | `road` | `Road_Traffic_Fine_Management_Process.txt` |
| BPI Challenge 2013 (Incidents) | `bpi2013` | `BPI_Challenge_2013_incidents.extract.txt` |
| BPI Challenge 2019 | `bpi2019` | `BPI_Challenge_2019.txt` |

**BPI Challenge 2019.** Download `BPI_Challenge_2019.zip` from the [Assets section of the v1.0.0 release](https://github.com/liuxp0602/DeepVAG/releases/tag/v1.0.0#assets). Extract `BPI_Challenge_2019.txt` directly into `data/`. The expected path is `data/BPI_Challenge_2019.txt`.

Before running Table 1 or an experiment with `--dataset all`, make sure all six
prepared `.txt` files listed below are present in `data/`.

## Installation

The reference environment used Windows, Python 3.13.1, PyTorch 2.7.1 on CPU, and PM4Py 2.7.23. From the repository root, install the pinned dependencies and run Table 1 to check that the scripts can read the six logs.

```bash
python -m pip install -r requirements.txt
python table1_log_statistics.py --output results/table1_log_statistics.csv
```

## Running the experiments

### Benchmark and ablation

```bash
python table2_benchmark.py --output results/table2_benchmark
python table3_ablation.py --output results/table3_ablation
```

Both commands use all six logs by default, with 60 training epochs where applicable. Table 2 runs each method once at seed 42. Table 3 runs each configuration at seeds 42–46 and reports means and sample standard deviations for quality scores and retained edge counts. The scripts also save the run configuration and per-run results.

Use `--dataset` to run a single log and `--methods` to select Table 2 methods by name. The optional `--baseline-timeout` sets a wall-clock limit in seconds per baseline worker. A timed-out run records the elapsed-time lower bound and leaves unavailable quality metrics missing.

```bash
python table2_benchmark.py --dataset sepsis --methods "Frequency DFG" --output results/sepsis_dfg
```

### Paper figures

The figure scripts read the manuscript values embedded in `core/paper_figures.py`. They can run independently of the training and evaluation scripts. The EPS filenames in the file list are the names referenced by the manuscript's LaTeX source.

```bash
python figure3_quality_comparison.py --output results/figures
python figure4_fitness_precision.py --output results/figures
python figure5_runtime_quality.py --output results/figures
python figure6_ablation.py --output results/figures
```

### Supplementary experiments

Both scripts pair runs by seed and use five seeds per setting by default. Use `--help` to see the available settings.

```bash
python supp1_nogat_neighborhood.py --output results/supp1_nogat_neighborhood
python supp2_noprior_thresholds.py --output results/supp2_noprior_thresholds
```

## Reproducibility notes

In verification runs on Domestic Declarations, IMd quality and ILP Miner soundness differed from the values reported in Table 2. The Table 3 rerun on that log matched the reported mean quality scores. Runtime measurements depend on the execution environment, and some manuscript Table 3 timing means differ from the historical seed-level records.

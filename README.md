# DeepVAG

DeepVAG discovers process models from event logs using graph-based bids and a Vickrey auction between fitness and precision agents. This repository includes six preprocessed logs, nine comparison methods, the complete model and five ablation variants, a stopping study, and a Petri net case study.

## Quick start

Run commands from the project root in a fresh Python environment. The reference setup uses Python 3.13.1 on Windows, CPU PyTorch 2.7.1 and PM4Py 2.7.23. Install the pinned dependencies first.

~~~bash
python -m pip install -r requirements.txt
python table1_log_statistics.py
python table2_benchmark.py --dataset domestic --methods "DeepVAG (Ours)"
~~~

The first experiment counts traces in the six input logs. The second command runs only DeepVAG on Domestic Declarations. Find the output in `results/table2_subset/table2.csv`. Use `--help` on each script for options. A full benchmark can take many hours on large logs.

## Experiments

| Command | Default experiment | Main files under results/ |
| --- | --- | --- |
| `python table1_log_statistics.py` | Counts cases, events, activities and variants | `table1_log_statistics/table1.csv` |
| `python table2_benchmark.py` | Ten methods, six logs, one run per method, seed 42 | `table2_benchmark/table2.csv` |
| `python table3_ablation.py` | Six variants, six logs, threshold 0.50, seeds 42–46 | `table3_ablation/table3.csv`, `table3_summary.csv` |
| `python table4_threshold_sensitivity.py` | Six variants on Sepsis Cases, threshold 0.40, seeds 42–46 | `table4_threshold_sensitivity/table4.csv`, `table4_summary.csv`, `paired_summary.csv` |
| `python supp1_convergence.py` | Record all 120 rounds per log and seed for paired comparisons | `supp1_convergence/curves.csv`, `metrics.csv`, `paired.csv`, `stopping_summary.csv` |
| `python supp2_case_study.py --edge-deletion` | Compare Inductive Miner, Frequency DFG and DeepVAG on Domestic Declarations at seed 42 | `supp2_case_study/paths.csv`, `models.csv`, `edge_deletion.csv`, `witnesses.json` and three PNML files |

Use a separate `--output` directory for each experiment or configuration to keep earlier measurements. Table 1 takes a file path. All other scripts take a directory. Table 2 uses `results/table2_subset` for a dataset or method subset unless an explicit output is given. No previous run is required.

### Input data

Each `.txt` file contains one preprocessed trace per line, with whitespace-separated activity labels and an `[EOC]` end-of-case marker. Use the dataset keys below with `--dataset`.

| Event log | Dataset key | File in `data/` |
| --- | --- | --- |
| Sepsis Cases | `sepsis` | `Sepsis Cases-Event Log2.txt` |
| Domestic Declarations | `domestic` | `DomesticDeclarations.txt` |
| BPI Challenge 2012 | `bpi2012` | `BPIC_Challenge_2012.extract.complete.txt` |
| Road Traffic Fine Management Process | `road` | `Road_Traffic_Fine_Management_Process.txt` |
| BPI Challenge 2013 (Incidents) | `bpi2013` | `BPI_Challenge_2013_incidents.extract.txt` |
| BPI Challenge 2019 | `bpi2019` | `BPI_Challenge_2019.txt` |

See [DATA_SOURCES.md](DATA_SOURCES.md) for attribution, preprocessing details and restrictions. The [software license](LICENSE) covers the original code. The logs retain their own terms.

### Benchmark and ablations

Use the exact method names from `TABLE2_METHODS` in `core/benchmark.py`. An optional timeout in seconds applies per baseline worker. A leading `>` indicates a time lower bound. Unavailable measurements are left unscored.

~~~bash
python table2_benchmark.py --dataset domestic --methods "DeepVAG (Ours)" "Frequency DFG" "Inductive Miner" --output results/domestic_check
python table2_benchmark.py --dataset sepsis --baseline-timeout 3600 --output results/sepsis_check
python table3_ablation.py --dataset domestic --repeats 1 --output results/ablation_check
python table3_ablation.py --output results/ablation_check --export-only
~~~

Tables 3 and 4 use Full, NoGAT, FirstPrice, EdgeParam, NoGame and NoPrior. Both support `--export-only` to rebuild summaries from the saved run configuration and per-seed rows. Quality scores and retained edges use the mean and sample standard deviation across seeds. The formatted time column reports mean total runtime. Training time is a separate metric. The per-log `evaluation_results_alignment_repeats.csv` records individual measurements, stopping rounds and reasons for trainable models.

### Training and evaluation

The round limit is 120. The default stop requires a mean topology residual below 0.01 and an unchanged pruned edge set for five consecutive rounds. The exported graph is the pruned graph at stopping. The full log is used for final evaluation. Hardware, thread counts and installed packages can affect timings and floating-point results.

The diagnostic run continues after recording the first stop. It writes one row per round to `curves.csv` and evaluates three graph snapshots per run. The `stable` row is the export at stopping, `last` is the graph at the round limit and `original` is the earlier late-selection control. The control only serves the paired comparison. Differences in `paired.csv` are stable minus control. Use `--early-only` for actual termination. Matching completed runs can be reused within a convergence directory.

~~~bash
python supp1_convergence.py --dataset domestic --seeds 42 --output results/diagnostic_check
python supp2_case_study.py --input results/diagnostic_check --edge-deletion --output results/case_check
~~~

The case study runs independently if `--input` is omitted. With an input directory, it uses the stable graph for the requested seed and verifies the data and implementation. The path labels S, R, E and A refer to submission, administrative rejection, an employee-attributed rejection record and administrative approval. The path table distinguishes case counts from occurrences. The optional deletion analysis removes edges from an already fitted graph without retraining.

## Implementation

- `core/benchmark.py` and `core/ablation.py` implement the training and evaluation routines.
- `core/stopping.py` defines the stopping check for the benchmark and ablations.
- `core/experiment_cli.py`, `core/ablation_runs.py` and `core/paired_results.py` handle inputs, output and aggregation.
- `core/convergence.py`, `core/diagnostic_trainer.py` and `core/study_utils.py` record diagnostic runs.
- `core/case_study.py` checks path feasibility and exports the Petri nets.

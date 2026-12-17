# Graph Reinforcement Learning for Job-Shop Scheduling (GIN + PPO)

Undergraduate project — **Graph Neural Networks + Reinforcement Learning, Project 2: Graph RL for (Dynamic) Job-Shop Scheduling**.

| | |
|---|---|
| **Team** | `[Student name 1 — ID]`, `[Student name 2 — ID]` |
| **Course / Department** | `[Course name — Department]` |
| **Instructor** | `[Instructor name]` |

A dispatching policy for the job-shop scheduling problem (JSSP) is learned with **proximal policy optimisation (PPO)** on top of a
**Graph Isomorphism Network (GIN)** that encodes the disjunctive graph of the partial schedule. The policy is trained on small
6×6 instances only and evaluated on unseen 6×6 … 20×15 instances, the Taillard ta01–ta10 benchmarks and scenarios with
machine-unavailability windows, against dispatching rules, an MLP+PPO agent (no GNN), a GIN trained by behaviour cloning
(no RL), an ablation without machine edges, and the OR-Tools CP-SAT solver.

<!-- RESULTS -->
## Results

Optimality gap (%) to the CP-SAT reference (proven optimal on 6×6/10×10, best found in 20 s on 15×15/20×15) or to the known optimum (Taillard); learned methods: mean ± std over 5 seeds; all policies trained on 6×6 only.

| Method | 6x6 | 10x10 | 15x15 | 20x15 | Taillard 15x15 |
|---|---|---|---|---|---|
| GIN + PPO (proposed) | 8.7 ± 0.6 | 17.0 ± 1.1 | 28.0 ± 3.7 | 33.4 ± 4.9 | 27.6 ± 3.6 |
| MLP + PPO (no GNN) | 6.7 ± 0.2 | 13.8 ± 1.1 | 18.3 ± 1.8 | 19.7 ± 2.7 | 18.9 ± 1.6 |
| GIN + BC (no RL) | 9.7 ± 0.9 | 20.2 ± 1.1 | 37.1 ± 2.1 | 49.1 ± 4.0 | 34.5 ± 2.3 |
| GIN + PPO w/o machine edges | 8.6 ± 0.4 | 17.3 ± 1.7 | 29.4 ± 4.3 | 37.6 ± 5.8 | 30.2 ± 5.4 |
| GIN + PPO v1 (fixed-scale features) | 9.8 ± 1.0 | 28.2 ± 6.9 | 125.8 ± 81.1 | 186.6 ± 135.0 | 132.1 ± 85.4 |
| MWKR rule | 16.2 | 21.6 | 27.0 | 28.5 | 26.9 |
| MOR rule | 14.2 | 22.0 | 26.0 | 27.8 | 26.8 |
| FIFO rule | 20.6 | 30.2 | 37.4 | 42.8 | 34.9 |
| SPT rule | 48.2 | 57.4 | 64.7 | 68.8 | 58.4 |
| CP-SAT solver | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |

Full tables, statistical tests, robustness and run times: `results/` and the executed notebook. Figures: `figures/`.

![Gap by test set](figures/fig_gap_by_size.png)

![Gantt charts](figures/fig_gantt.png)
<!-- /RESULTS -->

## Repository layout

| Path | Content |
|---|---|
| `JSSP_GNN_RL.ipynb` | **The project** — one executable notebook: instances, environment, baselines, models, training, evaluation, figures. Saved with outputs. |
| `results/` | Every number in the report: CP-SAT references, raw per-instance evaluations, summary tables, statistical tests, robustness, environment record. |
| `figures/` | All figures used in the report and slides. |
| `checkpoints/` | Trained models (`<method>_s<seed>_<config-hash>.pt`) and training curves (`.json`). |
| `report/` | Word report (`.docx`) and presentation (`.pptx`), plus the scripts that build them from `results/`. |
| `_dev/` | Development sources: the notebook is generated from `_dev/notebook.py` + the tested library `_dev/lib/` by `_dev/build_nb.py`; unit tests in `_dev/tests/`. |
| `docs/` | Design note and implementation plan. |

## Requirements

* Python ≥ 3.10 (experiments: Python 3.14), optional NVIDIA GPU (experiments: RTX 3050 Laptop 6 GB, CUDA 13.0).
* Packages: see `requirements.txt` (PyTorch, PyTorch Geometric, Gymnasium, OR-Tools, NumPy, pandas, SciPy, Matplotlib, Jupyter).

## Installation

```bash
git clone https://github.com/ahmedashrafmm/jssp-gnn-rl.git
cd jssp-gnn-rl
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # install the CUDA build of PyTorch first if you want GPU training
```

## How to run

**Everything (reproduces all results, ≈3–4 h on an RTX 3050; trained models are cached, so with the committed
`checkpoints/` and `results/` it only re-evaluates and redraws):**

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 JSSP_GNN_RL.ipynb
```

or open the notebook and *Run All*. To retrain from scratch, delete `checkpoints/` and `results/` first.

**Smoke test (≈3 min, tiny budgets, writes to `_quick/` so real results are never overwritten):**

```bash
JSSP_QUICK=1 jupyter nbconvert --to notebook --execute --output quick_check.ipynb JSSP_GNN_RL.ipynb
```

**Unit tests (simulator feasibility, Taillard generator, rules, CP-SAT, masking, size-agnostic models, learning):**

```bash
cd _dev && python -m pytest -q tests
```

**Google Colab:** upload or clone the repository, run `%pip install torch_geometric gymnasium ortools`, then *Run All*.

## Data

No external dataset is downloaded.

* **Random instances** are generated in the notebook (Taillard-style: durations U[1, 99], random machine order). Training
  uses a dedicated seed stream (≥ 1 000 000); validation (seed 10 000) and the test sets (seeds 20 000–50 000) are disjoint.
* **Taillard ta01–ta10** (15×15) are regenerated with the random generator and seeds published in E. Taillard,
  “Benchmarks for basic scheduling problems”, *European Journal of Operational Research* 64 (1993) 278–285; the
  notebook checks job 0 of ta01 against the published instance and uses the known optimal makespans as reference.

## Reproducibility

* 5 independent seeds (0–4) per learned method; results reported as mean ± standard deviation over seeds.
* Hyper-parameters are in `TrainConfig` (notebook Section 5) and saved with the hash in `results/environment.json`.
* Model selection uses the validation set only. Library versions, GPU and seeds are recorded in `results/environment.json`.

## Reused code, libraries and AI assistance

* Libraries: PyTorch, PyTorch Geometric (`DenseGINConv`), Gymnasium, Google OR-Tools (CP-SAT), NumPy, pandas, SciPy,
  Matplotlib. No pretrained models.
* The method follows *Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning* (Zhang et al.,
  NeurIPS 2020); the implementation here is written from scratch (simplified: append-only placement instead of left-shift
  insertion). We do not claim the GIN + PPO combination as novel.
* **AI assistance:** the code, experiments, report and slides were produced with the help of an AI coding assistant
  (Anthropic Claude, via Claude Code). The team reviewed the work and is responsible for its content.

## License

MIT — see `LICENSE`.

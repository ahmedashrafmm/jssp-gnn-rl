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

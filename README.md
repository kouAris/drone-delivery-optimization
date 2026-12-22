# Drone Delivery Optimization

Multi-drone delivery route optimization using exact solvers (MILP, Branch & Bound) and metaheuristics (Genetic Algorithm, Simulated Annealing, Memetic Algorithm).

## Project Structure

```
project/
├── app.py                          # Streamlit interactive app
├── drone_delivery_standalone.ipynb # Research notebook
├── requirements.txt
├── src/
│   ├── instance_generator.py       # Problem instance creation
│   ├── utils.py                    # Distance matrix, cost functions
│   ├── operators.py                # Neighbourhood operators (swap, relocate, 2-opt)
│   ├── exact_solver.py             # MILP (PuLP) + Branch & Bound
│   ├── genetic_algorithm.py        # GA solver
│   ├── simulated_annealing.py      # SA solver
│   ├── memetic_algorithm.py        # MA solver (GA + local search)
│   └── visualization.py            # Plotting utilities
├── data/                           # Generated benchmark JSON instances
└── results/                        # Experiment output CSV files
```

## Requirements

- Python 3.10+
- A MILP solver accessible by PuLP (CBC is bundled with PuLP by default)

## Installation

```bash
pip install -r requirements.txt
```

## Running the Interactive App

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. The app lets you:

1. Configure an instance (number of customers, drones, battery capacity, payload capacity, random seed)
2. Preview the instance on a map
3. Select any combination of solvers (MILP, B&B, GA, SA)
4. Run them and compare costs, runtimes, and route visualizations side by side

## Running the Research Notebook

```bash
jupyter notebook drone_delivery_standalone.ipynb
```

**Run cells in order.** Key sections:

| Cell range | Content |
|---|---|
| Cell 2 | Imports (standard libs + all `src/` modules) |
| Cell 3 | Generate the 10 benchmark instances → `data/` |
| Cell 5 | Generate and visualize a demo instance |
| Cells 8–14 | MILP formulations (3-index and multi-commodity flow) |
| Cells 18–23 | Search-space analysis and Branch & Bound |
| Cells 26–30 | GA and SA parameter tuning on small instances |
| Cell 32 | Full experimental study (MILP, B&B, GA, SA, MA) |
| Cells 34–43 | Convergence curves, benchmark tables, analysis |

## Generating Benchmark Instances Manually

```python
from src.instance_generator import generate_benchmark_suite
instances = generate_benchmark_suite(save_dir="data")
```

This produces 10 JSON files in `data/` with customer counts of 5, 7, 10, 12, 15, 17, 20, 22, 25, and 30.

## Solver Summary

| Solver | Best for | Time limit |
|---|---|---|
| MILP | Exact optimal, n ≤ ~15 | 120 s (default) |
| Branch & Bound | Exact optimal, n ≤ ~12 | 300 s (default) |
| Genetic Algorithm | Large instances, quality solutions | Configurable |
| Simulated Annealing | Large instances, fast convergence | Configurable |
| Memetic Algorithm | Best heuristic quality (GA + local search) | Configurable |

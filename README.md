# ML-Calculator-Template

**By: Jackson R. Tomski**

This is the starting point for every new ML project I build. It's set up the same way as all of my other calculator repos, so a new project starts with a working dev container, Docker Compose stack, CI, MLflow tracking, data checks, a synthetic data generator, and an API that [ML-Platform-UI](https://github.com/tomskija/ML-Platform-UI) can talk to on day one. It also drops straight into [ML-Dev-Workspace](https://github.com/tomskija/ML-Dev-Workspace) next to everything else.

It runs as-is. Out of the box it makes a synthetic tabular dataset, checks it, and fits a linear regression baseline, so the whole flow works end to end before I write any project code. One script renames everything for the new project.

---

## What's Inside

### Calculator

`templateCalculator/Calculator.py` follows the same flow as the rest of my repos:

```
input JSON → checkData → build or load dataset → data checks → model → MLflow logging → output wrapper
```

`dataset_mode` is `synthetic` or `existing` (point `csv_path` at your own CSV). `problemType` routes `PROB01` to `PROB04`. `PROB01` is the example baseline; the rest are empty slots.

The baseline splits first and fits the scaler inside an sklearn pipeline on the training data only, so nothing from the test set leaks into normalization. Worth keeping that pattern in whatever replaces it.

### Data Prep

| File | What it does |
|------|--------------|
| `syntheticData.py` | Tabular regression data where only some features drive the target, so you know the right answer |
| `dataChecks.py` | `checkSyntheticInputs` for generator inputs, `checkTabularData` for any CSV; both report every problem at once |
| `schema.py` | Input form definition served at `/schema`, defaults pulled from the data checks |
| `inputWrapper.py` / `outputWrapper.py` | Same `params` / `tables` JSON format as every other calculator |
| `mlFlowConfig.py` | MLflow server inside Docker, local SQLite otherwise |

### API

`api.py` follows the same contract as the other calculators, which is what lets the UI drive any of them without changes:

| Method | Endpoint                | Description                                        |
|--------|-------------------------|----------------------------------------------------|
| `GET`  | `/health`               | Check if the API is running                        |
| `GET`  | `/ready`                | Check the calculator and its schema load           |
| `GET`  | `/schema`               | Input form definition used by ML-Platform-UI       |
| `POST` | `/calculate`            | Submit a run with `{"inJson": {...}}`, returns `job_id` immediately |
| `GET`  | `/runs/{job_id}/status` | Poll run status: pending / queued / running / complete / failed |
| `GET`  | `/jobs/{job_id}/output` | Output params and tables once the run is complete |
| `GET`  | `/jobs`                 | List every job the API has seen                    |

### Tests

`tests/test_api.py` is the shared contract test, same in every calculator repo, and it builds its inputs from `/schema` the same way the UI does. `test_calculator.py` and `test_synthetic_data.py` cover the example code and get swapped out along with it.

---

## Starting a New Project

**1. Make the repo from the template:**

```bash
cd ~/Desktop/"Portfolio Building"/GitHubProjects
gh repo create tomskija/Soil-Moisture-ML --template tomskija/ML-Calculator-Template --public --clone
cd Soil-Moisture-ML
```

(Or use **Use this template** on GitHub and clone it.)

**2. Rename everything:**

```bash
python3 scripts/new_project.py \
    --repo Soil-Moisture-ML \
    --name soil \
    --package soilMoistureCalculator \
    --title "Soil Moisture" \
    --api-port 8004 \
    --mlflow-port 5004
```

That renames the package folder, swaps the names, ports and container names in every file, writes a starter README, and prints the entry for ML-Dev-Workspace. Ports 8000 to 8003 and 5000 to 5003 are already used by the other repos.

**3. Add it to the workspace:** paste the printed entry into `ML-Dev-Workspace/projects.json`, then:

```bash
cd ../ML-Dev-Workspace
python3 generate.py
docker compose --profile soil up -d
```

It shows up as a new card in the UI at http://localhost:5173.

**4. Make it yours:** replace the synthetic generator, data checks, schema fields and `PROB01` baseline with the real thing. Keep the input/output wrappers, `api.py` and `test_api.py` as they are.

---

## Getting Started

**You need:** Docker Desktop and VS Code with the Dev Containers extension.

Open the folder in VS Code and select **Reopen in Container**, then pick **standalone**. Docker Compose starts three services: the calculator, its FastAPI server, and an MLflow tracking server. If you have [ML-Dev-Workspace](https://github.com/tomskija/ML-Dev-Workspace) cloned next to this repo and running, pick **ML-Dev-Workspace** instead and this project joins the shared stack (shared MLflow and the ML Platform UI) without spinning up its own.

**Run the calculator:**
```bash
python templateCalculator/Calculator.py
```

**Run the test suite:**
```bash
pytest tests -v
```

**Without VS Code:**
```bash
docker compose up -d --build
docker compose exec calculator pytest tests -v
docker compose exec calculator python templateCalculator/Calculator.py
```

| Service   | URL                        |
|-----------|----------------------------|
| API       | http://localhost:8009      |
| API Docs  | http://localhost:8009/docs |
| MLflow UI | http://localhost:5009      |

---

## Configuration

| Parameter | What it does |
|-----------|--------------|
| `problemType` | `PROB01` (baseline) to `PROB04` |
| `dataset_mode` | `synthetic` or `existing` |
| `csv_path` | Your CSV (for `existing`) |
| `target_column` | Column to predict |
| `n_rows`, `n_features`, `n_informative` | Size of the synthetic dataset and how many features matter |
| `target_function` | `linear` or `nonlinear` |
| `noise_std`, `missing_fraction` | How noisy and gappy the synthetic data is |
| `test_size`, `split_seed` | Train/test split |
| `random_seed` | Same seed, same dataset |

See `tests/in_jsons/testCase01.json` for an example. Generated data goes to `Data/Synthetic/`, which is gitignored.

---

## Project Structure

```
ML-Calculator-Template/
├── .devcontainer/
│   ├── standalone/                     # Runs this repo on its own
│   └── workspace/                      # Joins the ML-Dev-Workspace stack (written by ML-Dev-Workspace's `generate.py`)
├── .github/workflows/ci.yml            # Builds the Docker stack, runs pytest and the calculator
├── templateCalculator/
│   ├── Calculator.py                   # Orchestrator with PROB01 to PROB04 slots
│   └── dataPrep/
│       ├── syntheticData.py            # Synthetic tabular data
│       ├── dataChecks.py               # Input and dataset checks
│       ├── schema.py                   # Input form definition served at /schema
│       ├── inputWrapper.py             # JSON input parser
│       ├── outputWrapper.py            # Output wrapper
│       └── mlFlowConfig.py             # MLflow (Docker server or local SQLite)
├── scripts/new_project.py              # Renames the template into a new project
├── tests/
│   ├── in_jsons/                       # pytest input configs
│   ├── test_api.py                     # Shared calculator contract tests
│   ├── test_synthetic_data.py
│   └── test_calculator.py
├── api.py                              # FastAPI, same calculator contract as PPML
├── conftest.py                         # pytest path config
├── Dockerfile                          # Python 3.11
├── Dockerfile.mlflow                   # MLflow server
├── docker-compose.yml                  # calculator, api, mlflow
└── requirements.txt
```

---

## Dependencies

Python 3.11 · numpy · pandas · scipy · scikit-learn · matplotlib · seaborn · openpyxl · mlflow · fastapi · uvicorn · pydantic · pytest

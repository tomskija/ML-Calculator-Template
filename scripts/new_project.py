##########################################################
"""
Turns a fresh copy of ML-Calculator-Template into a new project.

    python3 scripts/new_project.py --repo Soil-Moisture-ML --name soil --package soilMoistureCalculator \
        --title "Soil Moisture" --api-port 8004 --mlflow-port 5004

What it does:
    - renames the templateCalculator/ package folder
    - swaps the template's names, ports and container names in every text file
    - writes a starter README for the new project
    - prints the entry to paste into ML-Dev-Workspace/projects.json

Standard library only. Run it once, right after cloning.
"""
##########################################################
import os
import re
import sys
import json
import argparse
from os.path import dirname, abspath, join

ROOT = dirname(dirname(abspath(__file__)))
SKIP_DIRS = {'.git', 'node_modules', '__pycache__', 'Data', 'mlruns', '_to_delete'}
TEXT_EXT = {'.py', '.json', '.yml', '.yaml', '.md', '.txt', '.toml', '.cfg', '.ini', ''}


##########################################################
def parseArgs(argv=None):
    ap = argparse.ArgumentParser(description="Turn the template into a new project")
    ap.add_argument('--repo', required=True, help="Repo name, e.g. Soil-Moisture-ML")
    ap.add_argument('--name', required=True, help="Short lowercase name, e.g. soil (used by the UI and make P=)")
    ap.add_argument('--package', required=True, help="Python package folder, e.g. soilMoistureCalculator")
    ap.add_argument('--title', required=True, help="Display name, e.g. 'Soil Moisture'")
    ap.add_argument('--api-port', type=int, default=8004, help="API port (8000-8003 are taken by the other repos)")
    ap.add_argument('--mlflow-port', type=int, default=5004, help="Standalone MLflow host port")
    ap.add_argument('--github-user', default='tomskija')
    return ap.parse_args(argv)


##########################################################
def checkArgs(a):
    """Collect every problem with the arguments and stop once."""
    ######################################################
    errors = []
    if not re.fullmatch(r'[a-z][a-z0-9-]*', a.name): errors.append("--name must be lowercase letters, numbers or dashes")
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', a.package): errors.append("--package must be a valid Python identifier")
    if not re.fullmatch(r'[A-Za-z0-9._-]+', a.repo): errors.append("--repo can only use letters, numbers, dots, dashes, underscores")
    for flag, port in (('--api-port', a.api_port), ('--mlflow-port', a.mlflow_port)):
        if not (1024 <= port <= 65535): errors.append(f"{flag} must be between 1024 and 65535")
    if a.api_port == a.mlflow_port: errors.append("--api-port and --mlflow-port must differ")
    if not os.path.isdir(join(ROOT, 'templateCalculator')): errors.append("templateCalculator/ not found, has this already been renamed?")
    if errors:
        print("Can't continue:\n  - " + "\n  - ".join(errors)); sys.exit(1)


##########################################################
def replacements(a):
    """Order matters: longer, more specific tokens first."""
    run_prefix = re.sub(r'[^A-Za-z0-9]+', '_', a.title).strip('_')
    return [
        ('templateCalculator', a.package),
        ('ML-Calculator-Template', a.repo),
        ('ml-template', a.repo.lower()),
        ('Template Calculator', a.title),
        ('Template_Results', f'{run_prefix}_Results'),
        ('Template_Test01', f'{run_prefix}_Test01'),
        ("CALCULATOR_NAME = 'template'", f"CALCULATOR_NAME = '{a.name}'"),
        ("'name': 'template'", f"'name': '{a.name}'"),
        ('8009', str(a.api_port)),
        ('5009', str(a.mlflow_port)),
    ]


##########################################################
def textFiles():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            path = join(dirpath, fn)
            if os.path.splitext(fn)[1] in TEXT_EXT and path != abspath(__file__) and fn != 'README.md':
                yield path


##########################################################
def starterReadme(a):
    return f"""# {a.repo}

**By: Jackson R. Tomski**

What this project does and the question it answers.

---

## What's Inside

### Synthetic Dataset Generator

### Data Checks

### Calculator

`Calculator.py` follows the same flow as my other repos:

```
input JSON → checkData → build or load dataset → data checks → model → MLflow logging → output wrapper
```

---

## Getting Started

**You need:** Docker Desktop and VS Code with the Dev Containers extension.

```bash
git clone https://github.com/{a.github_user}/{a.repo}.git
cd {a.repo}
```

Open the folder in VS Code and select **Reopen in Container**. Docker Compose starts three services: the calculator, its FastAPI server, and an MLflow tracking server.

**Run the calculator:**
```bash
python {a.package}/Calculator.py
```

**Run the test suite:**
```bash
pytest tests -v
```

| Service   | URL                   |
|-----------|-----------------------|
| API       | http://localhost:{a.api_port}  |
| API Docs  | http://localhost:{a.api_port}/docs |
| MLflow UI | http://localhost:{a.mlflow_port} |

---

## API Endpoints

| Method | Endpoint                | Description                                        |
|--------|-------------------------|----------------------------------------------------|
| `GET`  | `/health`               | Check if the API is running                        |
| `GET`  | `/ready`                | Check the calculator and its schema load           |
| `GET`  | `/schema`               | Input form definition used by ML-Platform-UI       |
| `POST` | `/calculate`            | Submit a run with `{{"inJson": {{...}}}}`, returns `job_id` immediately |
| `GET`  | `/runs/{{job_id}}/status` | Poll run status: pending / queued / running / complete / failed |
| `GET`  | `/jobs/{{job_id}}/output` | Output params and tables once the run is complete |
| `GET`  | `/jobs`                 | List every job the API has seen                    |

---

## Configuration

| Parameter | What it does |
|-----------|--------------|
| `problemType` | `PROB01` to `PROB04` |
| `dataset_mode` | `synthetic` or `existing` |

---

## Project Structure

```
{a.repo}/
├── .devcontainer/standalone/devcontainer.json
├── .github/workflows/ci.yml
├── {a.package}/
│   ├── Calculator.py
│   └── dataPrep/
├── tests/
├── api.py
├── conftest.py
├── Dockerfile
├── Dockerfile.mlflow
├── docker-compose.yml
└── requirements.txt
```

---

## Dependencies

Python 3.11 · numpy · pandas · scipy · scikit-learn · matplotlib · seaborn · mlflow · fastapi · uvicorn · pydantic · pytest
"""


##########################################################
def workspaceEntry(a):
    return {
        "name": a.name, "label": a.repo, "repo": a.repo,
        "git": f"git@github.com:{a.github_user}/{a.repo}.git",
        "package": a.package, "cpus": 2, "memory": "4g",
        "api": {"port": a.api_port, "host_port": a.api_port + 100,
                "command": f"uvicorn api:app --host 0.0.0.0 --port {a.api_port} --reload"},
    }


##########################################################
def main(argv=None):
    ######################################################
    a = parseArgs(argv)
    checkArgs(a)
    swaps = replacements(a)
    changed = 0
    for path in textFiles():
        try:
            text = open(path, encoding='utf-8').read()
        except UnicodeDecodeError:
            continue
        new = text
        for old, rep in swaps: new = new.replace(old, rep)
        if new != text:
            open(path, 'w', encoding='utf-8').write(new); changed += 1
    os.rename(join(ROOT, 'templateCalculator'), join(ROOT, a.package))
    with open(join(ROOT, 'README.md'), 'w', encoding='utf-8') as f: f.write(starterReadme(a))
    ######################################################
    print(f"Renamed templateCalculator/ to {a.package}/, updated {changed} files, wrote a starter README.md")
    print("\nAdd this to ML-Dev-Workspace/projects.json, then run `python3 generate.py` there:\n")
    print(json.dumps(workspaceEntry(a), indent=2))


##########################################################
if __name__ == "__main__":
    main()
##########################################################

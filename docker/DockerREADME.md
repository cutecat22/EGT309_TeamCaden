# Docker environments

This folder has two Docker services. Neither needs Git: they use the project folder they sit in.
Install Docker Desktop and make sure it is running. Then open a terminal **in this `docker` folder**.

## 1. Development: view and run the code in JupyterLab

```bash
docker compose up --build
```

Open http://localhost:8888 in a browser. The project files are in the `/app` folder shown on the left.
Open `eda.ipynb` and choose Run > Run All Cells. Press Ctrl+C in the terminal to stop, then run
`docker compose down` to remove the container.

## 2. Pipeline: run the whole machine learning pipeline

```bash
docker compose run --rm --build pipeline
```

This builds a small image with the libraries from `requirements.txt` and runs `bash run.sh`: data ingestion
(SQLite), cleaning, training, tuning, evaluation and saving. It takes about 2 to 3 minutes, prints a comparison
table and exits. For a quick run (about 30 seconds) add the no-tuning option:

```bash
docker compose run --rm --build pipeline --no-tuning
```

Other options from `src/main.py` work the same way, for example
`docker compose run --rm pipeline --models random_forest --feature-sets A_sensors_only`.

The project folder is mounted into the container, so the results appear on your computer in `outputs/`
(comparison table, charts, tuned parameters) and `saved_model/` (the best model for each feature set).
All settings live in `src/config.yaml`.

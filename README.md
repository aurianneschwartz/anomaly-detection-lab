# Anomaly Detection in Log Files – MGL870 Project

This MGL870 project aims to use machine learning techniques for anomaly detection in system log files.

## Datasets

Two datasets are used in this project:

- **HDFS_v1**
- **OpenStack**

Both datasets are available for download from the Loghub repository:

> https://github.com/logpai/loghub

Download the datasets from Loghub and place them in a `data/` folder.

## Environment and Dependencies (uv)

This project uses **uv** (from Astral) to manage the Python environment and dependencies.

### Setup

1. Install **uv** (see the official [uv documentation](https://docs.astral.sh/uv/) for your platform).
2. From the root directory of the project, install dependencies and create the environment:

   ```bash
   uv sync
## Execution Order

To run the full processing and modeling pipeline, execute the scripts in the following order using uv run

```bash
uv run create_subfile.py
uv run data_parsing.py
uv run concatenate_files_parsed_openstack.py
uv run convert_event_ids.py
uv run create_event_count_matrix.py
uv run data_statistics.py
uv run supervised_model_training.py
uv run models_interpretation.py
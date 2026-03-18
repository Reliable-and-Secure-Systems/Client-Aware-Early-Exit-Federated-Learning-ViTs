# Federated-learning

This repository contains a federated learning prototype built around a Vision Transformer with multiple early exits. The main idea is to move from using early exits only at inference time to a depth-heterogeneous federated learning setting where each client trains only the prefix of the model up to its assigned exit.

## Project Goal

The project studies how client data complexity can be mapped to early-exit depth in federated learning:

- simpler clients can be assigned shallower subnetworks
- more complex clients can be assigned deeper subnetworks
- the server still keeps the full global model with all exits
- aggregation is mask-aware, so only actually updated parameters are averaged

This is inspired by:

- `HASA` for heterogeneity-aware subnet allocation
- `HeteroFL`, `FedRolex`, and `ScaleFL` for model-heterogeneous federated learning
- `DeeBERT`, `BERxiT`, and `LGViT` for early exiting in Transformer-based models

## Repository Structure

- `main.py`: main training and experiment entry point
- `models/vit.py`: Vision Transformer with multiple exits and prefix execution
- `src/client.py`: client-side training, evaluation, and complexity scoring
- `src/server.py`: server-side aggregation and evaluation logic
- `data/partition.py`: data loading and client partition generation
- `client_exit_framework_report.tex`: framework and design rationale report
- `client_exit_framework_report.pdf`: compiled framework report
- `client_exit_experiments_report.tex`: experiment and comparison report
- `client_exit_experiments_report.pdf`: compiled experiment report

## Environment Setup

This project uses a local virtual environment stored in `venv/`.

Activate it with:

```bash
source venv/bin/activate
```

Or run the project directly with:

```bash
./venv/bin/python main.py --help
```

## Main Experiment Policies

The implementation currently supports these allocation policies:

- `complexity_deeper`: clients with higher complexity are assigned to deeper exits
- `inverse`: clients with higher complexity are assigned to shallower exits
- `uniform`: all clients are assigned the same exit
- `full`: all clients train the deepest exit, i.e. the full model

## Example Commands

Run the main complexity-aware policy:

```bash
./venv/bin/python main.py --non_iid --num_users 6 --allocation_policy complexity_deeper --lr 0.001 --seed 42
```

Run the uniform baseline:

```bash
./venv/bin/python main.py --non_iid --num_users 6 --allocation_policy uniform --uniform_exit 3 --lr 0.001 --seed 42
```

Run the inverse baseline:

```bash
./venv/bin/python main.py --non_iid --num_users 6 --allocation_policy inverse --lr 0.001 --seed 42
```

Run the full-model baseline:

```bash
./venv/bin/python main.py --non_iid --num_users 6 --allocation_policy full --lr 0.001 --seed 42
```

## Key Outputs

During training, the script reports:

- client-to-exit assignments
- per-client training and evaluation metrics
- global test accuracy
- mean and worst client accuracy at assigned exits
- global per-exit diagnostics
- adaptive early-exit inference statistics

## Reports

Two reports are included in this repository:

- `client_exit_framework_report.pdf`: explains the framework, design choices, and code changes
- `client_exit_experiments_report.pdf`: summarizes the completed runs and compares the available policies

Open a PDF from terminal with:

```bash
open client_exit_framework_report.pdf
open client_exit_experiments_report.pdf
```

## Notes

- The CIFAR-10 downloaded dataset and the local `venv/` are excluded from version control.
- Stable runs required using a smaller learning rate with `AdamW` than the earlier unstable setup.
- The current reports summarize the completed runs that were available from captured outputs at the time they were written.

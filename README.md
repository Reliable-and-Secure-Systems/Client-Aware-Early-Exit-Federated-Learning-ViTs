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

## Supported Datasets

| Dataset | Classes | Train | Test | Resolution | Domain |
|---------|---------|-------|------|------------|--------|
| `cifar10` | 10 | 50,000 | 10,000 | 32×32 | Natural images |
| `cifar100` | 100 | 50,000 | 10,000 | 32×32 | Fine-grained natural images |
| `svhn` | 10 | 73,257 | 26,032 | 32×32 | Street-view digits |
| `fmnist` | 10 | 60,000 | 10,000 | 28×28 | Grayscale fashion items |

## Repository Structure

- `main.py`: main training and experiment entry point
- `models/vit.py`: Vision Transformer with multiple exits and prefix execution
- `src/client.py`: client-side training, evaluation, and complexity scoring
- `src/server.py`: server-side aggregation and evaluation logic
- `data/partition.py`: data loading and client partition generation
- `client_exit_framework_report.tex`: framework and design rationale report
- `client_exit_experiments_report.tex`: experiment and comparison report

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

## Allocation Policies

- `complexity_deeper`: clients with higher complexity are assigned to deeper exits
- `inverse`: clients with higher complexity are assigned to shallower exits
- `uniform`: all clients are assigned the same exit
- `full`: all clients train the deepest exit, i.e. the full model

## Training Enhancements

| Feature | Flag | Description |
|---------|------|-------------|
| Cosine LR Schedule | `--lr_schedule cosine` | Per-client cosine annealing (default) |
| RandAugment | `--use_randaugment` | Stronger data augmentation |
| Self-Distillation | `--distill_weight 0.5` | Deeper exits teach shallower exits |
| Server Momentum | `--server_momentum 0.9` | FedAvgM-style momentum |
| FedProx | `--fedprox_mu 0.01` | Proximal regularization for non-IID |
| Attention Dropout | `--attn_drop 0.1` | Regularization in attention layers |

## Example Commands

Run the enhanced complexity-aware policy on CIFAR-10:

```bash
python main.py --dataset cifar10 --non_iid --num_users 6 \
    --allocation_policy complexity_deeper --lr 0.001 --rounds 30 \
    --use_randaugment --distill_weight 0.5 --server_momentum 0.9 \
    --save_results results_cifar10_complexity.json
```

Run on CIFAR-100:

```bash
python main.py --dataset cifar100 --non_iid --num_users 6 \
    --allocation_policy complexity_deeper --lr 0.001 --rounds 50 \
    --use_randaugment --distill_weight 0.5 --server_momentum 0.9 \
    --save_results results_cifar100_complexity.json
```

Run on SVHN:

```bash
python main.py --dataset svhn --non_iid --num_users 6 \
    --allocation_policy complexity_deeper --lr 0.001 --rounds 30 \
    --use_randaugment --distill_weight 0.3 --server_momentum 0.9 \
    --save_results results_svhn_complexity.json
```

Run on Fashion-MNIST:

```bash
python main.py --dataset fmnist --non_iid --num_users 6 \
    --allocation_policy complexity_deeper --lr 0.001 --rounds 20 \
    --distill_weight 0.3 --server_momentum 0.9 \
    --save_results results_fmnist_complexity.json
```

Run with FedProx (add to any command):

```bash
python main.py --dataset cifar10 --non_iid --num_users 6 \
    --allocation_policy complexity_deeper --lr 0.001 --rounds 30 \
    --fedprox_mu 0.01 --server_momentum 0.9 \
    --save_results results_cifar10_fedprox.json
```

Full-model baseline:

```bash
python main.py --dataset cifar10 --non_iid --num_users 6 \
    --allocation_policy full --lr 0.001 --rounds 30 \
    --save_results results_cifar10_full.json
```

## Key Outputs

During training, the script reports:

- client-to-exit assignments
- per-client training and evaluation metrics
- global test accuracy
- mean and worst client accuracy at assigned exits
- global per-exit diagnostics
- adaptive early-exit inference statistics
- per-class accuracy (for datasets with ≤ 20 classes)

Results can be saved to JSON for comparison using `--save_results`.

## Reports

Two reports are included in this repository:

- `client_exit_framework_report.pdf`: explains the framework, design choices, and code changes
- `client_exit_experiments_report.pdf`: summarizes the completed runs and compares the available policies

## Notes

- The downloaded datasets and the local `venv/` are excluded from version control.
- Stable runs require using `--lr 0.001` with AdamW (this is now the default).
- For CIFAR-100, non-IID tiers are scaled (easy: 10 classes, medium: 40, hard: 100).
- Fashion-MNIST images are resized to 32×32 and replicated to 3 channels for ViT compatibility.

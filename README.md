# Client-Aware Federated Early-Exit Vision Transformer

This repository contains the implementation of a **multi-exit Vision Transformer (ViT)** for heterogeneous federated learning.

The project studies how early-exit inference can be adapted at both the **client level** and the **individual sample level** instead of using one fixed exit rule for every client and every input.

The framework supports:

- heterogeneous client training depths
- client-complexity profiling
- client-specific early-exit thresholds
- sample-level uncertainty-aware routing
- robustness-aware routing
- coverage-aware federated aggregation
- IID and non-IID client partitions
- FGSM and PGD evaluation
- multi-exit self-distillation

---

## Project Goal

The main goal is to study the **accuracy–computation trade-off** of adaptive early-exit inference in heterogeneous federated learning.

A standard early-exit system may use the same confidence threshold for every client and every sample. This project instead considers two different sources of difficulty:

1. **Client-level difficulty**  
   Different clients may have different label distributions and different model confidence.

2. **Sample-level uncertainty**  
   Even within the same client, some inputs are easier than others.

The general idea is:

- easy and confident samples can exit earlier
- difficult or uncertain samples can continue to deeper Transformer stages
- harder clients can receive more conservative inference behavior
- heterogeneous client subnet updates are aggregated only where parameters were actually trained

---

## Main Components

### Client-Aware Complexity

Each client receives a complexity score based on:

- normalized label entropy
- shallow-exit confidence

The current implementation uses:

```text
complexity_score =
    0.65 * normalized_label_entropy
    + 0.35 * (1 - mean_shallow_confidence)
````

A higher score represents a more difficult client.

The default profiling uses the first two shallow exits.

The coefficients are fixed design choices and are not learned from the test set.

---

### Multi-Exit Vision Transformer

The model contains multiple intermediate classifiers called **exit heads**.

Instead of always evaluating the full model:

```text
Input -> Exit 1 -> Exit 2 -> Exit 3 -> ... -> Final Exit
```

an input may terminate at an earlier stage when the corresponding exit rule is satisfied.

The current default architecture uses a ViT with up to **6 exits**.

---

### Adaptive Early-Exit Routing

The implementation supports several inference policies.

#### Fixed Threshold

A sample exits when its maximum class confidence exceeds a fixed threshold.

Example:

```text
threshold = 0.6
```

If an exit predicts its most likely class with confidence greater than `0.6`, inference can stop at that exit.

---

#### Resource-Aware Global Adaptive Routing

The threshold can be adjusted using sample-level difficulty.

The routing logic considers signals such as:

- prediction entropy
- confidence
- exit depth

More difficult samples are encouraged to continue to deeper exits.

---

#### Client-Specific Routing

Each client can receive a different threshold based on its complexity score.

Conceptually:

```text
client_threshold =
    base_threshold
    + difficulty_weight * client_complexity
```

Harder clients therefore receive a more conservative threshold.

---

#### Robustness-Aware Routing

The robustness-aware rule adds uncertainty information from the current sample.

The implementation uses signals such as:

- predictive entropy
- maximum confidence
- top-1 / top-2 probability margin

Highly uncertain samples are more likely to continue to deeper exits.

This mechanism is an adaptive routing strategy and should not be interpreted as certified adversarial robustness.

---

## Coverage-Aware Federated Aggregation

Clients may train different depths of the shared model.

For example:

```text
Client A -> trains through Exit 6
Client B -> trains through Exit 4
Client C -> trains through Exit 3
```

A parameter belonging to a deeper layer may therefore not be updated by every client.

The server performs **coverage-aware aggregation**:

- only clients that actually trained a parameter contribute to its average
- clients whose subnet did not contain that parameter are excluded
- if no selected client updated a parameter, the previous global value is retained

This prevents missing subnet parameters from being treated as valid updates.

---

## Supported Datasets

| DatasetClassesTraining SamplesTest SamplesInput Type |     |                   |                   |                             |
| ---------------------------------------------------- | --- | ----------------- | ----------------- | --------------------------- |
| `cifar10`                                            | 10  | 50,000            | 10,000            | Natural images              |
| `cifar100`                                           | 100 | 50,000            | 10,000            | Fine-grained natural images |
| `svhn`                                               | 10  | 73,257            | 26,032            | Street-view digits          |
| `fmnist`                                             | 10  | 60,000            | 10,000            | Fashion images              |
| `tinyimagenet`                                       | 200 | dataset-dependent | dataset-dependent | Natural images              |

> **Note:** `TinyImageNet` is not the same dataset as ImageNet-1K.

---

## Repository Structure

```text
Federated-learning/
│
├── main.py
│
├── data/
│   └── partition.py
│
├── models/
│   └── vit.py
│
└── src/
    ├── client.py
    └── server.py
```

### `main.py`

Main experiment controller.

Responsibilities include:

- parsing command-line arguments
- loading datasets
- partitioning data among clients
- creating client and server objects
- computing client complexity profiles
- assigning client depths/exits
- running federated learning rounds
- collecting client updates
- calling server aggregation
- evaluating the global model
- evaluating early-exit policies
- running robustness evaluation
- saving experiment results

Important default settings include:

```text
clients             = 6
rounds              = 30
local epochs        = 5
local batch size    = 128
learning rate       = 0.001
LR schedule         = cosine
base threshold      = 0.6
distillation weight = 0.1
distillation temp   = 3.0
```

---

### `data/partition.py`

Responsible for dataset preparation and client partition generation.

It supports:

- dataset loading
- preprocessing
- IID random splitting
- label-skew non-IID partitioning
- Dirichlet partitioning
- client class-distribution statistics

For Dirichlet non-IID partitioning:

```text
larger alpha  -> clients are more similar
smaller alpha -> stronger label skew / greater heterogeneity
```

Example:

```text
alpha = 0.5   -> moderate heterogeneity
alpha = 0.1   -> strong heterogeneity
alpha = 0.05  -> very strong heterogeneity
```

---

### `models/vit.py`

Defines the multi-exit Vision Transformer and its inference rules.

Main class:

```text
ViTWithExits
```

Important functionality includes:

```text
forward_until_exit(...)
```

Runs the network only up to a specified exit.

```text
forward_adaptive(...)
```

Implements the fixed-threshold early-exit baseline.

```text
forward_adaptive_resource_aware(...)
```

Adjusts the exit decision based on sample difficulty and depth.

```text
forward_adaptive_client_specific(...)
```

Uses a client-specific threshold.

```text
forward_adaptive_robustness_aware(...)
```

Uses additional uncertainty signals including entropy, confidence and class margin.

The file also contains:

```text
EarlyExitLoss
```

which trains the active exit heads and supports self-distillation from deeper exits to shallower exits.

---

### `src/client.py`

Represents one federated client.

Each client stores information such as:

- its local dataset
- number of samples
- assigned exit
- complexity score
- local training history

Important functionality includes:

```text
train(...)
```

Performs local client training.

Local training uses AdamW and can support:

- MixUp
- CutMix
- multi-exit loss
- self-distillation
- FedProx regularization
- limited-depth subnet training

The important client profiling method is:

```text
compute_complexity_profile(...)
```

It estimates client difficulty using label entropy and shallow-exit confidence.

---

### `src/server.py`

Represents the central federated server.

It owns the global model and handles:

- client update aggregation
- coverage-aware aggregation
- global evaluation
- per-exit evaluation
- full-depth evaluation
- adaptive inference evaluation
- client-specific evaluation
- robustness-aware evaluation
- FGSM evaluation
- PGD evaluation

The central aggregation function performs parameter-level coverage checking before averaging client updates.

---

## Exit Assignment

Client training depth is controlled through:

```bash
--exit_assignment
```

Available modes are:

### `requirement`

```bash
--exit_assignment requirement
```

Uses target accuracy and proof-of-concept resource constraints such as hardware capability and latency budget.

The current requirement-aware resource values are simulated unless replaced with deployment measurements.

---

### `complexity`

```bash
--exit_assignment complexity
```

Uses the client complexity profile to determine the assigned depth.

When this mode is selected, `--allocation_policy` controls how complexity maps to depth.

---

### `uniform`

```bash
--exit_assignment uniform
```

All clients receive the same training depth.

---

### `full`

```bash
--exit_assignment full
```

Every client trains the full model.

---

## Complexity Allocation Policies

When using:

```bash
--exit_assignment complexity
```

the following allocation policies are available.

### Complexity Deeper

```bash
--allocation_policy complexity_deeper
```

More difficult clients receive deeper subnetworks.

---

### Inverse

```bash
--allocation_policy inverse
```

More difficult clients receive shallower subnetworks.

This policy is mainly useful as a comparison or ablation.

---

### Uniform

```bash
--allocation_policy uniform
```

All clients receive the same depth.

---

### Full

```bash
--allocation_policy full
```

All clients train the complete model.

---

## Data Partitioning

### IID

The default random partition distributes shuffled samples across clients.

Example:

```bash
python main.py \
    --dataset cifar10 \
    --num_users 6 \
    --partition_strategy random
```

---

### Dirichlet Non-IID

For label-skew experiments:

```bash
python main.py \
    --dataset cifar100 \
    --num_users 6 \
    --non_iid \
    --partition_strategy dirichlet \
    --dirichlet_alpha 0.1
```

The Dirichlet concentration parameter controls the strength of heterogeneity.

---

## Training Features

| FeatureArgumentDescription |                        |                                             |
| -------------------------- | ---------------------- | ------------------------------------------- |
| AdamW                      | default optimizer      | Local client optimization                   |
| Cosine LR                  | `--lr_schedule cosine` | Cosine learning-rate schedule               |
| RandAugment                | `--use_randaugment`    | Stronger image augmentation                 |
| MixUp                      | `--mixup_alpha`        | Mixes training samples                      |
| CutMix                     | `--cutmix_alpha`       | Region-based sample mixing                  |
| Self-Distillation          | `--distill_weight`     | Deeper exits teach shallower exits          |
| Distillation Temperature   | `--distill_temp`       | Softens teacher predictions                 |
| FedProx                    | `--fedprox_mu`         | Proximal regularization for non-IID clients |
| Server Momentum            | `--server_momentum`    | FedAvgM-style server momentum               |
| Attention Dropout          | `--attn_drop`          | Transformer attention regularization        |

Default self-distillation parameters:

```text
distill_weight = 0.1
distill_temp   = 3.0
```

---

## Adaptive Inference Configuration

Important adaptive-routing parameters include:

```text
fixed threshold          = 0.60
adaptive base threshold  = 0.60
minimum threshold        = 0.45
maximum threshold        = 0.95
difficulty weight        = 0.25
robustness weight        = 0.20
resource/depth weight    = 0.10
```

These values are fixed implementation choices rather than parameters learned from the test set.

---

## Example Commands

### Show All Options

```bash
python main.py --help
```

---

### Basic CIFAR-10 Experiment

```bash
python main.py \
    --dataset cifar10 \
    --num_users 6 \
    --rounds 30
```

---

### CIFAR-10 with Complexity-Based Exit Assignment

```bash
python main.py \
    --dataset cifar10 \
    --num_users 6 \
    --rounds 30 \
    --exit_assignment complexity \
    --allocation_policy complexity_deeper \
    --use_randaugment \
    --distill_weight 0.1 \
    --save_results results_cifar10_complexity.json
```

---

### CIFAR-100 Dirichlet Non-IID

```bash
python main.py \
    --dataset cifar100 \
    --num_users 6 \
    --rounds 200 \
    --epochs 5 \
    --local_bs 64 \
    --lr 0.0005 \
    --non_iid \
    --partition_strategy dirichlet \
    --dirichlet_alpha 0.1 \
    --exit_assignment full \
    --distill_weight 0.1 \
    --save_results results_cifar100_alpha01.json
```

---

### Stronger Non-IID Partition

```bash
python main.py \
    --dataset cifar100 \
    --num_users 6 \
    --rounds 200 \
    --non_iid \
    --partition_strategy dirichlet \
    --dirichlet_alpha 0.05
```

---

### Full-Depth Federated Baseline

```bash
python main.py \
    --dataset cifar10 \
    --num_users 6 \
    --exit_assignment full \
    --rounds 30
```

---

### Uniform Client Depth

```bash
python main.py \
    --dataset cifar10 \
    --num_users 6 \
    --exit_assignment uniform \
    --uniform_exit 3 \
    --rounds 30
```

---

### FedProx

```bash
python main.py \
    --dataset cifar100 \
    --num_users 6 \
    --non_iid \
    --partition_strategy dirichlet \
    --dirichlet_alpha 0.1 \
    --fedprox_mu 0.01
```

---

### Server Momentum / FedAvgM

```bash
python main.py \
    --dataset cifar10 \
    --num_users 6 \
    --server_momentum 0.5
```

---

## Adaptive Early-Exit Evaluation

Adaptive evaluation compares multiple routing policies.

It can include:

- fixed threshold
- resource-aware adaptive threshold
- client-specific threshold
- robustness-aware threshold

Example:

```bash
python main.py \
    --dataset cifar100 \
    --num_users 6 \
    --adaptive_eval \
    --fixed_threshold 0.6 \
    --adaptive_base_threshold 0.6
```

---

## Robustness Evaluation

The repository supports adversarial stress testing using:

- FGSM
- PGD

These attacks are used for **evaluation only**.

The model is not adversarially trained by these options.

---

### FGSM Evaluation

```bash
python main.py \
    --dataset cifar100 \
    --num_users 6 \
    --adaptive_eval \
    --robustness_eval \
    --fgsm_epsilons 0.0001 0.001 0.01
```

---

### PGD Evaluation

```bash
python main.py \
    --dataset cifar100 \
    --num_users 6 \
    --adaptive_eval \
    --robustness_eval \
    --pgd_eval \
    --pgd_epsilons 0.0001 0.001 0.01 \
    --pgd_steps 10
```

---

## Main Metrics

The training and evaluation pipeline can report:

- global test accuracy
- global test loss
- mean client accuracy
- worst-client accuracy
- per-client accuracy
- per-exit accuracy
- exit distribution
- average exit depth
- estimated computation saving
- model size
- transmitted data
- training time
- inference time
- client complexity score

Results can be exported to JSON using:

```bash
--save_results <path>
```

Example:

```bash
--save_results sweep_results/cifar100_alpha01_seed42.json
```

---

## Computation Saving

The main early-exit saving metric is based on the average exit depth.

For a model with `L` exits:

```text
saving = 100 * (1 - average_exit_depth / L)
```

Example:

```text
model depth       = 6
average exit      = 4
estimated saving  ≈ 33.3%
```

This should primarily be interpreted as a **depth-based computation proxy**.

It is not automatically equivalent to:

- exact wall-clock speed-up
- exact FLOP reduction
- exact energy reduction

unless these quantities are measured separately.

---

## Client-Level vs Sample-Level Adaptation

The framework intentionally distinguishes two types of adaptation.

### Client-Level

Uses information about the client's overall local dataset.

Examples:

- label distribution
- label entropy
- mean shallow-exit confidence

This produces a client complexity score.

---

### Sample-Level

Uses information from the current input.

Examples:

- prediction entropy
- maximum confidence
- top-1/top-2 class margin

This controls whether the current sample exits or continues deeper.

---

## Experimental Interpretation

A deeper average exit generally means:

```text
higher computation
lower computation saving
potentially better prediction accuracy
```

A shallower average exit generally means:

```text
lower computation
higher computation saving
potentially larger accuracy loss
```

The goal of adaptive routing is therefore not simply to maximize early exiting, but to obtain a useful **accuracy–computation operating point**.

---

## Important Scope Notes

- Early-exit computation saving is primarily depth-based.
- FGSM and PGD are used as robustness stress tests.
- The framework does not claim certified adversarial robustness.
- Requirement-aware latency and hardware constraints are currently proof-of-concept values unless replaced with real device measurements.
- Client-complexity and adaptive-threshold coefficients are fixed design choices.
- `TinyImageNet` and `ImageNet-1K` should not be treated as the same dataset.
- Model and experiment settings can be changed through command-line arguments.

---

## Local Environment

If a local virtual environment is already available:

```bash
source venv/bin/activate
```

Then inspect the available options with:

```bash
python main.py --help
```

or:

```bash
./venv/bin/python main.py --help
```

---

## Research Focus

The implementation is designed to investigate the following question:

> Can early-exit inference in federated learning be adapted to both client heterogeneity and individual sample uncertainty while preserving a useful balance between predictive accuracy and computation?

The project combines:

```text
Federated Learning
        +
Heterogeneous Client Training
        +
Multi-Exit Vision Transformers
        +
Client-Aware Thresholding
        +
Sample-Level Uncertainty
        +
Coverage-Aware Aggregation
```

to study this question experimentally.

```

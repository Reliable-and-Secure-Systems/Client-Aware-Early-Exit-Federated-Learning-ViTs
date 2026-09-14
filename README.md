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

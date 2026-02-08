# Bradley-Terry Reward Model Training

> Train a reward model that learns to score LLM responses based on human preferences, enabling automated feedback for alignment pipelines.

## Overview

### What is this?

This workflow trains a **Bradley-Terry reward model** — a neural network that learns to predict which of two LLM responses a human would prefer. Given a prompt and two responses, the model assigns a higher score to the preferred one, learning a general-purpose "reward function" from pairwise comparison data.

### Why use this?

Aligning language models with human preferences requires a signal for what makes a response "good." Collecting human feedback for every training example is expensive and slow. A reward model solves this by learning from a relatively small set of human comparisons, then generalizing to score new responses automatically. This enables:

- **Automated labeling** for online alignment methods (DPO, KTO, PPO)
- **Scalable feedback** without continuous human annotation
- **Quality filtering** of generated responses at scale

### When to use this?

Use this workflow when you need to:

- Build a reward model for an **online iterative alignment pipeline**
- Score and rank LLM outputs for quality assessment
- Create labeled preference data from unlabeled model samples
- Evaluate response quality across different model checkpoints

**Example use cases:**
- Training a reward model on UltraFeedback to score Llama-3 outputs
- Building an automated labeler for an online DPO training loop
- Scoring responses from multiple models to select the best one per prompt

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (A100 recommended for 8B+ parameter models)
- ~40 GB GPU memory for 8B parameter models, ~80 GB for 13B+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-contextualai-halos-reward-model-training.git
cd workflow-contextualai-halos-reward-model-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train a reward model on UltraFeedback Binarized
python scripts/train.py \
    loss=bradley-terry \
    model=llama \
    datasets=[ultrabin] \
    exp_name=llama3-8B-reward \
    ++model.name_or_path=meta-llama/Meta-Llama-3-8B \
    ++cache_dir=./output
```

For multi-GPU training with FSDP:

```bash
accelerate launch --config_file fsdp_config.yaml --main_process_port 29501 \
    scripts/train.py \
    loss=bradley-terry \
    model=llama \
    datasets=[ultrabin] \
    exp_name=llama3-8B-reward \
    ++model.name_or_path=meta-llama/Meta-Llama-3-8B
```

---

## Project Structure

```
workflow-contextualai-halos-reward-model-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # Hydra configuration
│   ├── config.yaml                  # Main training config
│   ├── template.jinja               # Default chat template
│   ├── loss/
│   │   └── bradley-terry.yaml       # Bradley-Terry loss config
│   └── model/
│       ├── base_model.yaml          # Base model defaults
│       ├── llama.yaml               # Llama-specific config
│       ├── mistral.yaml             # Mistral-specific config
│       └── qwen.yaml                # Qwen-specific config
├── src/                             # Core library
│   ├── data/
│   │   ├── dataset.py               # Example and Dataset classes
│   │   ├── loaders.py               # HuggingFace dataset loaders
│   │   └── dataloader.py            # PairedPreferenceDataLoader
│   ├── models/
│   │   └── bradley_terry.py         # AutoModelForBradleyTerry
│   ├── training/
│   │   └── trainer.py               # BradleyTerryTrainer
│   └── utils/
│       └── helpers.py               # Utility functions
├── scripts/                         # Entry points
│   ├── train.py                     # Main training script
│   ├── evaluate.py                  # Model evaluation
│   └── score.py                     # Score prompt-response pairs
└── examples/
    └── sample_pairwise_data.json    # Example data format
```

**Why this structure?** This follows ML training conventions where `src/` contains reusable library code organized by responsibility (data, models, training, utils), `config/` holds Hydra YAML configs for experiment management, and `scripts/` provides clear entry points. This separation makes it easy to swap datasets, models, or hyperparameters without touching the training logic.

---

## Configuration

Training is configured through [Hydra](https://hydra.cc/), which composes YAML config files and supports command-line overrides.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `loss` | Loss type (use `bradley-terry`) | Required |
| `model` | Model architecture (`llama`, `mistral`, `qwen`) | Required |
| `datasets` | List of dataset names | Required |
| `exp_name` | Experiment name for output directory and W&B | Required |
| `model.name_or_path` | HuggingFace model ID or local path | Required |
| `lr` | Learning rate | `5e-6` |
| `n_epochs` | Number of training epochs | `1` |
| `model.batch_size` | Global batch size | `32` |
| `model.max_length` | Max sequence length (prompt + response) | `1250` |
| `model.max_prompt_length` | Max prompt length | `625` |
| `eval_every` | Evaluate every N examples | `1024` |
| `warmup` | Fraction of training for LR warmup | `0.10` |
| `cache_dir` | Output directory for checkpoints | `.cache/` |
| `wandb.enabled` | Enable Weights & Biases logging | `true` |
| `model.activation_checkpointing` | Enable gradient checkpointing | `true` |
| `model.gradient_accumulation_steps` | Gradient accumulation steps | `1` |

### Supported Datasets

| Name | Source | Type |
|------|--------|------|
| `ultrabin` | HuggingFaceH4/ultrafeedback_binarized | Binarized preferences |
| `shp` | stanfordnlp/SHP | Human preferences from Reddit |
| `hh` | Anthropic/hh-rlhf | Helpful-Harmless preferences |
| `oasst` | OpenAssistant/oasst1 | Ranked responses |
| `ultrafeedback_armorm` | princeton-nlp/llama3-ultrafeedback-armorm | ArmoRM-labeled |

You can also pass a path to a local JSON file in the pairwise feedback format (see `examples/sample_pairwise_data.json`).

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Preference Data

Choose one or more preference datasets. Each example needs a prompt, a preferred response, and a rejected response:

```bash
# Use a built-in dataset
datasets=[ultrabin]

# Combine multiple datasets
datasets=[shp,hh]

# Use a local JSON file
datasets=[/path/to/my_feedback.json]
```

#### 2. Configure Training

Select the model architecture and hyperparameters:

```bash
python scripts/train.py \
    loss=bradley-terry \
    model=llama \
    datasets=[ultrabin] \
    exp_name=my-reward-model \
    ++model.name_or_path=meta-llama/Meta-Llama-3-8B \
    ++lr=1e-5 \
    ++n_epochs=2 \
    ++model.batch_size=16 \
    ++cache_dir=./output
```

#### 3. Train the Reward Model

The training script handles:
- Loading the base language model and adding a classification head
- Iterating over preference pairs with the `PairedPreferenceDataLoader`
- Computing Bradley-Terry loss: `BCE(sigmoid(score_chosen - score_rejected), 1)`
- Periodic evaluation reporting reward accuracy on a held-out set
- Logging to Weights & Biases (disable with `++wandb.enabled=false`)

#### 4. Evaluate the Model

After training, evaluate on test data:

```bash
python scripts/evaluate.py \
    --model_path ./output/my-reward-model/FINAL \
    --datasets ultrabin \
    --split test
```

#### 5. Score New Responses

Use the trained model to score arbitrary prompt-response pairs:

```bash
python scripts/score.py \
    --model_path ./output/my-reward-model/FINAL \
    --input_file samples.json \
    --output_file scored_samples.json
```

### Advanced Options

**Resume from checkpoint:**
```bash
python scripts/train.py ... \
    ++model.from_checkpoint=./output/my-reward-model/step-2048
```

**Use LoRA for parameter-efficient training:**
```bash
python scripts/train.py ... \
    ++model.use_peft=true \
    ++model.peft.lora_r=64 \
    ++model.peft.lora_alpha=256
```

**Disable W&B logging:**
```bash
python scripts/train.py ... ++wandb.enabled=false ++debug=true
```

**Save intermediate checkpoints:**
```bash
python scripts/train.py ... ++intermediate_checkpoints=true
```

---

## How It Works

The **Bradley-Terry model** learns a reward function `r(x, y)` that assigns a scalar score to a (prompt, response) pair. For a preference pair where response A is preferred over B:

```
P(A > B) = sigmoid(r(x, A) - r(x, B))
```

The loss is binary cross-entropy, pushing the model to assign higher scores to preferred responses:

```
L = -log(sigmoid(r(x, chosen) - r(x, rejected)))
```

The model architecture is a standard language model backbone (e.g., Llama, Mistral) with a 2-class classification head replacing the language modeling head. The second logit (`logits[:, 1]`) serves as the reward score.

---

## References

- [HALOs: Human-Aligned Language Optimizations](https://github.com/ContextualAI/HALOs) — Source implementation
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306) — Related paper
- [Bradley-Terry Model](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) — Statistical framework

---

## License

This project is based on the [HALOs](https://github.com/ContextualAI/HALOs) repository by Contextual AI. See the original repository for license details.

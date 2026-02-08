#!/usr/bin/env python3
"""
Train a Bradley-Terry reward model on pairwise preference data.

This script is the main entry point for training. It loads the Hydra configuration,
initializes the model, data loaders, optimizer, and trainer, then runs training
with periodic evaluation.

Usage:
    # Single GPU
    python scripts/train.py loss=bradley-terry model=llama \
        datasets=[ultrabin] exp_name=llama3-8B-reward \
        ++model.name_or_path=meta-llama/Meta-Llama-3-8B \
        ++cache_dir=/path/to/output

    # Multi-GPU with FSDP
    accelerate launch --config_file fsdp_config.yaml --main_process_port 29501 \
        scripts/train.py loss=bradley-terry model=llama \
        datasets=[ultrabin] exp_name=llama3-8B-reward \
        ++model.name_or_path=meta-llama/Meta-Llama-3-8B

    # With custom hyperparameters
    python scripts/train.py loss=bradley-terry model=llama \
        datasets=[shp,hh] exp_name=my-reward-model \
        ++model.name_or_path=meta-llama/Meta-Llama-3-8B \
        ++lr=1e-5 ++n_epochs=2 ++model.batch_size=16
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Set

import torch
torch.backends.cuda.matmul.allow_tf32 = True

import hydra
import wandb
from omegaconf import OmegaConf, DictConfig
from transformers import AutoTokenizer, set_seed
from accelerate import Accelerator, DistributedDataParallelKwargs
from torch.optim.lr_scheduler import LinearLR, LambdaLR, SequentialLR

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.bradley_terry import AutoModelForBradleyTerry
from src.data.dataloader import PairedPreferenceDataLoader
from src.training.trainer import BradleyTerryTrainer

logger = logging.getLogger(__name__)


def main(config: DictConfig) -> None:
    """
    Main entry point for Bradley-Terry reward model training.

    Validates configuration, initializes model, data loaders, optimizer,
    and scheduler, then starts training with the BradleyTerryTrainer.

    Args:
        config: Hydra configuration object.
    """
    OmegaConf.resolve(config)

    missing_keys: Set[str] = OmegaConf.missing_keys(config)
    if missing_keys:
        raise ValueError(f"Got missing keys in config:\n{missing_keys}")

    set_seed(config.seed)

    # Initialize Accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        project_dir=config.local_run_dir,
        kwargs_handlers=[ddp_kwargs],
        step_scheduler_with_optimizer=config.step_scheduler_with_optimizer,
    )

    if accelerator.state.fsdp_plugin is not None:
        accelerator.state.fsdp_plugin.transformer_layer_cls_to_wrap = config.model.block_name

    # Calculate microbatch sizes
    if config.model.batch_size % (accelerator.num_processes * config.model.gradient_accumulation_steps) == 0:
        config.model.microbatch_size = config.model.batch_size // (
            accelerator.num_processes * config.model.gradient_accumulation_steps
        )
    else:
        raise ValueError(
            f"{config.model.batch_size} must be divisible by "
            f"num_processes ({accelerator.num_processes}) * "
            f"gradient_accumulation_steps ({config.model.gradient_accumulation_steps})"
        )

    if config.model.eval_batch_size % (accelerator.num_processes * config.model.gradient_accumulation_steps) == 0:
        config.model.eval_microbatch_size = config.model.eval_batch_size // (
            accelerator.num_processes * config.model.gradient_accumulation_steps
        )
    else:
        raise ValueError(
            f"{config.model.eval_batch_size} must be divisible by "
            f"num_processes * gradient_accumulation_steps"
        )

    if config.eval_every % config.model.batch_size != 0:
        accelerator.print('WARNING: eval_every must be divisible by batch_size')
        config.eval_every = config.eval_every - config.eval_every % config.model.batch_size
        accelerator.print(f'Setting eval_every to {config.eval_every}')

    accelerator.print(OmegaConf.to_yaml(config))

    if accelerator.is_main_process:
        os.makedirs(config.local_run_dir, exist_ok=True)
        accelerator.print(f"Experiment directory: {config.local_run_dir}")

        if config.wandb.enabled:
            os.environ['WANDB_CACHE_DIR'] = config.cache_dir
            wandb.init(
                entity=config.wandb.entity,
                project=config.wandb.project,
                config=OmegaConf.to_container(config),
                dir=config.cache_dir,
                name=config.exp_name,
            )

        config_path = os.path.join(config.local_run_dir, 'config.yaml')
        with open(config_path, 'w') as f:
            OmegaConf.save(config, f)

    # Prepare tokenizer
    tokenizer_name = config.model.tokenizer_name_or_path or config.model.name_or_path
    accelerator.print(f'Loading tokenizer: {tokenizer_name}')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Set default chat template if needed
    if not tokenizer.chat_template:
        template_path = Path(__file__).resolve().parent.parent / "config" / "template.jinja"
        if template_path.exists():
            tokenizer.chat_template = template_path.read_text()
            accelerator.print("Default chat template set.")

    # Handle special tokens
    special_tokens = []
    for token in config.get("template_tokens", []):
        if token not in tokenizer.vocab:
            special_tokens.append(token)

    num_tokens_added = 0
    if special_tokens:
        num_tokens_added = tokenizer.add_special_tokens(
            {"additional_special_tokens": special_tokens}
        )

    # Resume from checkpoint
    if config.model.from_checkpoint and not config.online:
        num_skip = json.load(
            open(os.path.join(config.model.from_checkpoint, 'metrics.json'))
        ).get('counter', 0)
    else:
        num_skip = 0

    # Create data loaders
    accelerator.print('Loading data...')
    data_loader_kwargs = dict(
        process_index=accelerator.process_index,
        num_processes=accelerator.num_processes,
        max_length=config.model.max_length,
        max_prompt_length=config.model.max_prompt_length,
        seed=config.seed,
    )

    train_iterator = PairedPreferenceDataLoader(
        config.train_datasets,
        tokenizer,
        split='train',
        microbatch_size=config.model.microbatch_size,
        global_batch_size=config.model.batch_size,
        n_epochs=config.n_epochs,
        n_examples=config.n_examples,
        num_skip=num_skip,
        **data_loader_kwargs,
    )
    eval_iterator = PairedPreferenceDataLoader(
        config.test_datasets,
        tokenizer,
        split='test',
        microbatch_size=config.model.eval_microbatch_size,
        global_batch_size=config.model.batch_size,
        n_examples=config.n_eval_examples,
        n_epochs=(1 if config.n_eval_examples is None else None),
        **data_loader_kwargs,
    )

    # Load policy model
    policy_kwargs = {
        'torch_dtype': getattr(torch, config.model.policy_dtype),
        'attn_implementation': (
            config.model.attn_implementation
            if config.model.policy_dtype in ["float16", "bfloat16"]
            else "eager"
        ),
    }
    policy_path = config.model.from_checkpoint or config.model.load_from or config.model.name_or_path
    accelerator.print(f'Loading model from {policy_path}')
    policy = AutoModelForBradleyTerry.from_pretrained(policy_path, **policy_kwargs)

    if num_tokens_added:
        policy.resize_token_embeddings(len(tokenizer))

    if config.model.activation_checkpointing:
        policy.gradient_checkpointing_enable()

    # Create optimizer and scheduler
    accelerator.print("Creating optimizer and scheduler")
    optimizer = getattr(torch.optim, config.optimizer)(
        policy.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2),
    )

    warmup_steps = int(train_iterator.num_training_steps * config.warmup)
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
    )
    main_scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)

    accelerator.print(f"Total training steps: {train_iterator.num_training_steps}")
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_steps],
    )

    # Resume optimizer/scheduler state from checkpoint
    if config.model.from_checkpoint:
        optimizer_state = optimizer.state_dict()
        optimizer_state.update(
            torch.load(os.path.join(config.model.from_checkpoint, "optimizer.pt"))
        )
        optimizer.load_state_dict(optimizer_state)

        scheduler_state = torch.load(
            os.path.join(config.model.from_checkpoint, "scheduler.pt")
        )
        scheduler.load_state_dict(scheduler_state)
        del optimizer_state, scheduler_state

    # Initialize trainer and start training
    trainer = BradleyTerryTrainer(
        tokenizer,
        config,
        train_iterator,
        eval_iterator,
        accelerator,
        optimizer,
        scheduler,
        policy,
    )

    trainer.train()
    trainer.save(
        os.path.join(config.local_run_dir, 'FINAL'),
        metrics={'counter': trainer.example_counter},
    )
    accelerator.end_training()

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


@hydra.main(version_base=None, config_path="../config", config_name="config")
def hydra_main(config: DictConfig) -> None:
    main(config)


if __name__ == '__main__':
    hydra_main()

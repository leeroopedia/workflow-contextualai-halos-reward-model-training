"""
BradleyTerryTrainer: training loop for Bradley-Terry reward models.

Implements the full training loop including forward pass, loss computation,
evaluation, logging, and checkpointing for Bradley-Terry reward models
trained on pairwise preference data.
"""

import contextlib
import gc
import json
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import AutoTokenizer

from ..data.dataloader import PairedPreferenceDataLoader
from ..models.bradley_terry import AutoModelForBradleyTerry
from ..utils.helpers import delete_dicts, formatted_dict, pad_to_length


class BradleyTerryTrainer:
    """
    Trainer for Bradley-Terry reward models.

    Trains a model to assign higher reward scores to preferred responses
    over rejected ones using binary cross-entropy loss on the score difference.

    The Bradley-Terry model predicts P(A > B) = sigmoid(score_A - score_B),
    where score_X is the model's predicted reward for response X.

    Args:
        tokenizer: HuggingFace tokenizer.
        config: Hydra configuration.
        train_iterator: Training data loader.
        eval_iterator: Evaluation data loader.
        accelerator: HuggingFace Accelerator instance.
        optimizer: PyTorch optimizer.
        scheduler: Learning rate scheduler.
        policy: The Bradley-Terry model to train.
    """

    policy_hf_model_class = AutoModelForBradleyTerry
    use_reference_model = False

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        config: DictConfig,
        train_iterator: PairedPreferenceDataLoader,
        eval_iterator: PairedPreferenceDataLoader,
        accelerator: Accelerator,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        policy: nn.Module,
        **kwargs,
    ):
        self.seed = config.seed
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.accelerator = accelerator
        self.config = config
        self.run_dir = config.local_run_dir

        self.tokenizer = tokenizer
        self.example_counter = 0
        self.batch_counter = 0

        self.policy = policy
        self.policy_dtype = getattr(torch, config.model.policy_dtype)

        self.train_iterator = train_iterator
        self.eval_iterator = eval_iterator
        self.optimizer = optimizer
        self.scheduler = scheduler

        # Prepare model and optimizer with accelerator
        self.policy, self.optimizer, self.scheduler = self.accelerator.prepare(
            self.policy, self.optimizer, self.scheduler
        )

    def concatenated_inputs(
        self, batch: Dict[str, Union[List, torch.LongTensor]]
    ) -> Dict[str, torch.LongTensor]:
        """
        Concatenate chosen and rejected inputs into a single tensor.

        The first half of the batch contains chosen examples,
        the second half contains rejected examples.

        Args:
            batch: Batch with 'chosen_combined_*' and 'rejected_combined_*' keys.

        Returns:
            Dict with concatenated tensors under 'concatenated_*' keys.
        """
        max_length = max(
            batch['chosen_combined_input_ids'].shape[1],
            batch['rejected_combined_input_ids'].shape[1],
        )
        concatenated_batch = {}

        for k in batch:
            if k.startswith('chosen') and isinstance(batch[k], torch.Tensor):
                pad_value = -100 if 'labels' in k else 0
                concatenated_key = k.replace('chosen', 'concatenated')
                concatenated_batch[concatenated_key] = pad_to_length(
                    batch[k], max_length, pad_value=pad_value
                )

        for k in batch:
            if k.startswith('rejected') and isinstance(batch[k], torch.Tensor):
                pad_value = -100 if 'labels' in k else 0
                concatenated_key = k.replace('rejected', 'concatenated')
                concatenated_batch[concatenated_key] = torch.cat(
                    (
                        concatenated_batch[concatenated_key],
                        pad_to_length(batch[k], max_length, pad_value=pad_value),
                    ),
                    dim=0,
                )

        return concatenated_batch

    def forward(
        self,
        model: AutoModelForBradleyTerry,
        batch: Dict[str, Union[List, torch.LongTensor]],
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        """
        Run the model on concatenated chosen + rejected inputs.

        Args:
            model: The Bradley-Terry model.
            batch: Input batch with chosen and rejected examples.

        Returns:
            chosen_logits: Raw logits for chosen examples (microbatch_size, 2).
            rejected_logits: Raw logits for rejected examples (microbatch_size, 2).
        """
        concatenated_batch = self.concatenated_inputs(batch)

        with self.accelerator.autocast():
            all_outputs = model(
                concatenated_batch['concatenated_combined_input_ids'],
                attention_mask=concatenated_batch['concatenated_combined_attention_mask'],
            )

        microbatch_size = batch['chosen_combined_input_ids'].shape[0]
        chosen_logits = all_outputs.logits[:microbatch_size]
        rejected_logits = all_outputs.logits[microbatch_size:]

        return chosen_logits, rejected_logits

    def loss(
        self,
        batch: Dict,
        policy_chosen_logits: torch.FloatTensor,
        policy_rejected_logits: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """
        Compute the Bradley-Terry loss.

        The loss is binary cross-entropy on sigmoid(chosen_score - rejected_score),
        encouraging the model to assign higher scores to chosen responses.

        Args:
            batch: Input batch (unused but kept for API consistency).
            policy_chosen_logits: Model logits for chosen examples (microbatch_size, 2).
            policy_rejected_logits: Model logits for rejected examples (microbatch_size, 2).

        Returns:
            losses: Scalar loss value.
            chosen_rewards: Detached reward scores for chosen examples.
            rejected_rewards: Detached reward scores for rejected examples.
        """
        chosen_scores = policy_chosen_logits[:, 1]
        rejected_scores = policy_rejected_logits[:, 1]

        logits = chosen_scores - rejected_scores
        labels = torch.ones_like(logits)
        losses = F.binary_cross_entropy_with_logits(logits, labels)

        return losses, chosen_scores.detach(), rejected_scores.detach()

    def get_batch_metrics(
        self,
        batch: Dict[str, Union[List, torch.LongTensor]],
        mode: str = 'train',
    ) -> Tuple[torch.FloatTensor, Dict]:
        """
        Compute loss and metrics for a batch.

        Args:
            batch: Input batch.
            mode: Either 'train' or 'eval'.

        Returns:
            loss: Scalar loss for backward pass.
            metrics: Dict of gathered metrics (rewards, accuracies, margins).
        """
        metrics = {}

        policy_chosen_logits, policy_rejected_logits = self.forward(self.policy, batch)
        losses, chosen_rewards, rejected_rewards = self.loss(
            batch, policy_chosen_logits, policy_rejected_logits
        )

        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        metrics[f'rewards_{mode}/chosen'] = self.accelerator.gather(chosen_rewards.detach())
        metrics[f'rewards_{mode}/rejected'] = self.accelerator.gather(rejected_rewards.detach())
        metrics[f'rewards_{mode}/accuracies'] = self.accelerator.gather(reward_accuracies.detach())
        metrics[f'rewards_{mode}/margins'] = self.accelerator.gather(
            (chosen_rewards - rejected_rewards).detach()
        )
        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.detach()).mean()

        return losses.mean(), metrics

    def eval(self) -> Dict[str, Dict]:
        """
        Run evaluation over the full test set.

        Returns:
            Dict with 'metadata' (config) and 'results' (averaged metrics).
        """
        self.accelerator.print(f'Running evaluation after {self.example_counter} train examples')
        self.policy.eval()

        all_eval_metrics = defaultdict(list)

        iterator = self.eval_iterator
        if self.accelerator.is_main_process:
            iterator = tqdm(iterator, desc='Computing eval metrics')

        for eval_batch in iterator:
            eval_batch = {
                k: v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v
                for k, v in eval_batch.items()
            }
            with torch.no_grad():
                _, eval_metrics = self.get_batch_metrics(eval_batch, mode='eval')

            for k, v in eval_metrics.items():
                all_eval_metrics[k].extend(
                    torch.as_tensor(v).reshape(-1).float().cpu().numpy().tolist()
                )

        mean_eval_metrics = {}
        for k, v in all_eval_metrics.items():
            if len(v) > 0:
                mean_eval_metrics[k] = sum(v) / len(v)

        delete_dicts(all_eval_metrics)
        self._free_memory()

        if self.accelerator.is_main_process and self.config.wandb.enabled:
            wandb.log(mean_eval_metrics, step=self.example_counter)

        return {
            'metadata': OmegaConf.to_container(self.config),
            'results': formatted_dict(mean_eval_metrics),
        }

    def train(self) -> None:
        """
        Run the full training loop with periodic evaluation and checkpointing.

        Iterates over the training data, computing gradients with gradient
        accumulation, logging metrics, and periodically evaluating.
        """
        self.accelerator.print(
            f'Using {self.config.optimizer} optimizer with learning rate {self.config.lr}'
        )

        last_log = None
        batch_metrics = defaultdict(list)
        accumulated_batches = []

        for train_batch in self.train_iterator:
            # Evaluation
            if (
                accumulated_batches == []
                and (
                    (self.example_counter % self.config.eval_every == 0)
                    or (self.example_counter == 0 and self.config.do_first_eval)
                )
            ):
                results = self.eval()

                if self.example_counter > 0:
                    if self.config.debug:
                        self.accelerator.print('skipping save in debug mode')
                    elif self.config.intermediate_checkpoints:
                        output_dir = os.path.join(self.run_dir, f'step-{self.example_counter}')
                        self.accelerator.print(f'creating checkpoint to write to {output_dir}...')
                        self.save(output_dir, results['results'])

                self.accelerator.print(results['results'])
                delete_dicts(results)

            # Gradient accumulation
            accumulated_batches.append(train_batch)
            if len(accumulated_batches) < self.config.model.gradient_accumulation_steps:
                continue

            self.policy.train()
            start_time = time.time()
            self.optimizer.zero_grad()

            for batch_idx, batch in enumerate(accumulated_batches):
                sync_context = (
                    contextlib.nullcontext()
                    if batch_idx + 1 == len(accumulated_batches)
                    else self.accelerator.no_sync(self.policy)
                )
                with sync_context:
                    batch = {
                        k: v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }
                    loss, metrics = self.get_batch_metrics(batch)
                    loss = loss / self.config.model.gradient_accumulation_steps
                    self.accelerator.backward(loss)
                    delete_dicts(batch)

                    for k, v in metrics.items():
                        batch_metrics[k].extend(
                            torch.as_tensor(v).reshape(-1).float().cpu().numpy().tolist()
                        )

            grad_norm = self.accelerator.clip_grad_norm_(
                self.policy.parameters(), self.config.model.max_grad_norm
            )
            batch_metrics['grad_norm'].extend(
                torch.as_tensor(grad_norm).reshape(-1).float().cpu().numpy().tolist()
            )

            self.optimizer.step()
            self.scheduler.step()

            step_time = time.time() - start_time
            examples_per_second = self.config.model.batch_size / step_time
            batch_metrics['examples_per_second'].append(examples_per_second)

            self.batch_counter += 1
            self.example_counter += self.config.model.batch_size

            if last_log is None or time.time() - last_log > self.config.minimum_log_interval_secs:
                mean_train_metrics = {}
                for k, v in batch_metrics.items():
                    if len(v) > 0:
                        mean_train_metrics[k] = sum(v) / len(v)

                mean_train_metrics['counters/examples'] = self.example_counter
                mean_train_metrics['counters/updates'] = self.batch_counter
                mean_train_metrics['counters/lr'] = self.scheduler.get_last_lr()[0]
                self.accelerator.print(
                    f'train stats after {self.batch_counter} steps: '
                    f'{formatted_dict(mean_train_metrics)}'
                )

                if self.config.wandb.enabled and self.accelerator.is_main_process:
                    wandb.log(mean_train_metrics, step=self.example_counter)

                last_log = time.time()
                batch_metrics = defaultdict(list)
            else:
                self.accelerator.print(
                    f'skipping logging after {self.example_counter} examples '
                    f'to avoid logging too frequently'
                )

            delete_dicts(metrics)
            accumulated_batches = []
            self._free_memory()

    def save(
        self,
        output_dir: Optional[str] = None,
        metrics: Optional[Dict] = None,
    ) -> None:
        """
        Save model checkpoint, tokenizer, optimizer, and scheduler state.

        Args:
            output_dir: Directory to save to. Defaults to run_dir/step-{counter}.
            metrics: Training metrics to save alongside the model.
        """
        if metrics is None:
            metrics = {}

        self.accelerator.print("Saving...")
        if output_dir is None:
            output_dir = os.path.join(self.run_dir, f'step-{self.example_counter}')

        if self.accelerator.is_main_process:
            os.makedirs(output_dir, exist_ok=True)
            self.accelerator.print("Saving tokenizer...")
            self.tokenizer.save_pretrained(output_dir)

            with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
                metrics['counter'] = self.example_counter
                json.dump(metrics, f)

        self.accelerator.wait_for_everyone()
        self.accelerator.print("Saving state...")

        optimizer = self.accelerator.unwrap_model(self.optimizer)
        scheduler = self.accelerator.unwrap_model(self.scheduler)
        if self.accelerator.is_main_process:
            optimizer_state = {
                'state_dict': optimizer.state_dict(),
                'class': optimizer.__class__.__name__,
            }
            torch.save(optimizer_state, os.path.join(output_dir, "optimizer.pt"))
            torch.save(scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))

        self.accelerator.wait_for_everyone()
        self.accelerator.print("Saving model...")

        state_dict = self.accelerator.get_state_dict(self.policy)
        unwrapped_model = self.accelerator.unwrap_model(self.policy)

        unwrapped_model.save_pretrained(
            output_dir,
            is_main_process=self.accelerator.is_main_process,
            save_function=self.accelerator.save,
            state_dict=state_dict,
            safe_serialization=False,
        )

        self.accelerator.wait_for_everyone()

    def _free_memory(self) -> None:
        """Free GPU memory."""
        torch.cuda.empty_cache()
        self.accelerator.free_memory()
        gc.collect()

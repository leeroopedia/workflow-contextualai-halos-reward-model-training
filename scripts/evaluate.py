#!/usr/bin/env python3
"""
Evaluate a trained Bradley-Terry reward model on preference data.

Loads a saved reward model checkpoint and evaluates its accuracy at
distinguishing preferred from rejected responses on a test dataset.

Usage:
    python scripts/evaluate.py \
        --model_path /path/to/reward-model/FINAL \
        --datasets ultrabin \
        --split test \
        --batch_size 8 \
        --max_length 1250

    python scripts/evaluate.py \
        --model_path /path/to/reward-model/FINAL \
        --datasets shp hh \
        --split test
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.bradley_terry import AutoModelForBradleyTerry
from src.data.dataloader import PairedPreferenceDataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_reward_model(
    model_path: str,
    dataset_names: List[str],
    split: str = 'test',
    batch_size: int = 8,
    max_length: int = 1250,
    max_prompt_length: int = 625,
) -> dict:
    """
    Evaluate a Bradley-Terry reward model on preference data.

    Args:
        model_path: Path to the saved reward model checkpoint.
        dataset_names: List of dataset names to evaluate on.
        split: Data split to use ('test').
        batch_size: Evaluation batch size.
        max_length: Maximum sequence length.
        max_prompt_length: Maximum prompt length.

    Returns:
        Dict with evaluation metrics (accuracy, mean chosen/rejected rewards, margin).
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load model and tokenizer
    logger.info(f"Loading model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForBradleyTerry.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    # Load data
    logger.info(f"Loading datasets: {dataset_names}")
    data_loader = PairedPreferenceDataLoader(
        dataset_names,
        tokenizer,
        split=split,
        microbatch_size=batch_size,
        global_batch_size=batch_size,
        max_length=max_length,
        max_prompt_length=max_prompt_length,
        n_epochs=1,
        seed=42,
    )

    # Evaluate
    total_correct = 0
    total_examples = 0
    all_chosen_rewards = []
    all_rejected_rewards = []

    logger.info("Running evaluation...")
    for batch in tqdm(data_loader, desc="Evaluating"):
        batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        with torch.no_grad():
            # Concatenate chosen and rejected
            max_len = max(
                batch['chosen_combined_input_ids'].shape[1],
                batch['rejected_combined_input_ids'].shape[1],
            )

            def pad(tensor, length):
                if tensor.shape[1] >= length:
                    return tensor
                padding = torch.full(
                    (tensor.shape[0], length - tensor.shape[1]),
                    tokenizer.pad_token_id,
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                return torch.cat([tensor, padding], dim=1)

            def pad_mask(tensor, length):
                if tensor.shape[1] >= length:
                    return tensor
                padding = torch.zeros(
                    tensor.shape[0], length - tensor.shape[1],
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                return torch.cat([tensor, padding], dim=1)

            input_ids = torch.cat([
                pad(batch['chosen_combined_input_ids'], max_len),
                pad(batch['rejected_combined_input_ids'], max_len),
            ], dim=0)
            attention_mask = torch.cat([
                pad_mask(batch['chosen_combined_attention_mask'], max_len),
                pad_mask(batch['rejected_combined_attention_mask'], max_len),
            ], dim=0)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            mb_size = batch['chosen_combined_input_ids'].shape[0]
            chosen_scores = logits[:mb_size, 1]
            rejected_scores = logits[mb_size:, 1]

        correct = (chosen_scores > rejected_scores).float()
        total_correct += correct.sum().item()
        total_examples += correct.shape[0]
        all_chosen_rewards.extend(chosen_scores.cpu().tolist())
        all_rejected_rewards.extend(rejected_scores.cpu().tolist())

    accuracy = total_correct / total_examples if total_examples > 0 else 0
    mean_chosen = sum(all_chosen_rewards) / len(all_chosen_rewards) if all_chosen_rewards else 0
    mean_rejected = sum(all_rejected_rewards) / len(all_rejected_rewards) if all_rejected_rewards else 0

    results = {
        'accuracy': accuracy,
        'total_examples': total_examples,
        'mean_chosen_reward': mean_chosen,
        'mean_rejected_reward': mean_rejected,
        'mean_margin': mean_chosen - mean_rejected,
    }

    logger.info("Evaluation Results:")
    logger.info(f"  Accuracy:            {accuracy:.4f}")
    logger.info(f"  Total examples:      {total_examples}")
    logger.info(f"  Mean chosen reward:  {mean_chosen:.4f}")
    logger.info(f"  Mean rejected reward:{mean_rejected:.4f}")
    logger.info(f"  Mean margin:         {mean_chosen - mean_rejected:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Bradley-Terry reward model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--model_path', type=str, required=True,
        help='Path to the saved reward model checkpoint directory.',
    )
    parser.add_argument(
        '--datasets', type=str, nargs='+', required=True,
        help='Dataset names to evaluate on (e.g., ultrabin shp hh).',
    )
    parser.add_argument(
        '--split', type=str, default='test',
        help='Data split to use (default: test).',
    )
    parser.add_argument(
        '--batch_size', type=int, default=8,
        help='Evaluation batch size (default: 8).',
    )
    parser.add_argument(
        '--max_length', type=int, default=1250,
        help='Maximum sequence length (default: 1250).',
    )
    parser.add_argument(
        '--max_prompt_length', type=int, default=625,
        help='Maximum prompt length (default: 625).',
    )
    args = parser.parse_args()

    evaluate_reward_model(
        model_path=args.model_path,
        dataset_names=args.datasets,
        split=args.split,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
    )


if __name__ == '__main__':
    main()

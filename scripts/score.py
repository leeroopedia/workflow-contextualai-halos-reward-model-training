#!/usr/bin/env python3
"""
Score (prompt, response) pairs using a trained Bradley-Terry reward model.

Takes a JSON file of prompt-response pairs and outputs reward scores for each.
Useful for validating a trained reward model or for generating labels for
online alignment pipelines.

Usage:
    python scripts/score.py \
        --model_path /path/to/reward-model/FINAL \
        --input_file samples.json \
        --output_file scored_samples.json \
        --batch_size 16

Input JSON format:
    [
        {"prompt": "What is the capital of France?", "response": "Paris is the capital of France."},
        {"prompt": "Explain gravity.", "response": "Gravity is a fundamental force..."}
    ]

Output JSON format:
    [
        {"prompt": "...", "response": "...", "reward_score": 1.234},
        ...
    ]
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.bradley_terry import AutoModelForBradleyTerry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def score_samples(
    model_path: str,
    input_file: str,
    output_file: str,
    batch_size: int = 16,
    max_length: int = 1250,
) -> List[Dict]:
    """
    Score prompt-response pairs with a Bradley-Terry reward model.

    Args:
        model_path: Path to saved reward model checkpoint.
        input_file: Path to input JSON file.
        output_file: Path to write scored output.
        batch_size: Number of samples to process at once.
        max_length: Maximum sequence length for tokenization.

    Returns:
        List of dicts with added 'reward_score' field.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForBradleyTerry.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    # Load input data
    logger.info(f"Loading samples from {input_file}")
    with open(input_file, 'r') as f:
        samples = json.load(f)

    logger.info(f"Scoring {len(samples)} samples...")
    results = []

    for i in tqdm(range(0, len(samples), batch_size), desc="Scoring"):
        batch_samples = samples[i:i + batch_size]

        # Format as chat messages and tokenize
        texts = []
        for sample in batch_samples:
            prompt = sample['prompt']
            response = sample['response']

            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]

            if tokenizer.chat_template:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            else:
                text = f"{prompt}\n{response}"

            texts.append(text)

        encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        ).to(device)

        with torch.no_grad():
            outputs = model(
                encodings['input_ids'],
                attention_mask=encodings['attention_mask'],
            )
            scores = outputs.logits[:, 1].cpu().tolist()

        for sample, score in zip(batch_samples, scores):
            result = {**sample, 'reward_score': score}
            results.append(result)

    # Write output
    logger.info(f"Writing scored samples to {output_file}")
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    mean_score = sum(r['reward_score'] for r in results) / len(results)
    logger.info(f"Mean reward score: {mean_score:.4f}")
    logger.info(f"Score range: [{min(r['reward_score'] for r in results):.4f}, "
                f"{max(r['reward_score'] for r in results):.4f}]")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Score prompt-response pairs with a Bradley-Terry reward model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--model_path', type=str, required=True,
        help='Path to the saved reward model checkpoint.',
    )
    parser.add_argument(
        '--input_file', type=str, required=True,
        help='Path to input JSON file with prompt-response pairs.',
    )
    parser.add_argument(
        '--output_file', type=str, required=True,
        help='Path to write scored output JSON.',
    )
    parser.add_argument(
        '--batch_size', type=int, default=16,
        help='Batch size for scoring (default: 16).',
    )
    parser.add_argument(
        '--max_length', type=int, default=1250,
        help='Maximum sequence length (default: 1250).',
    )
    args = parser.parse_args()

    score_samples(
        model_path=args.model_path,
        input_file=args.input_file,
        output_file=args.output_file,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == '__main__':
    main()

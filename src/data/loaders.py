"""
Dataset loading functions for common preference datasets.

Each function loads a specific dataset from HuggingFace Hub and converts it
into the internal Dataset format with pairwise preference annotations.
Supported datasets include SHP, HH, UltraFeedback, OASST, and ArmoRM-labeled data.
"""

import json
import random
import re
from typing import Dict, List

import datasets
import pandas as pd
import tqdm

from .dataset import Dataset, Example
from ..utils import rank0_print, on_rank0


def get_shp(split: str, seed: int = 0) -> Dataset:
    """
    Load the Stanford Human Preferences dataset.

    Filters preference pairs to only keep pairs where the score ratio is at least 2.
    Limits to 5 pairs per prompt to prevent over-fitting.

    Args:
        split: One of 'train' or 'test'.
        seed: Random seed for pair sampling.

    Returns:
        Dataset with pairwise preference annotations.
    """
    MAX_PAIRS_PER_PROMPT = 5
    MIN_SCORE_RATIO = 2

    rank0_print(f'Loading SHP dataset ({split} split) from Huggingface...')
    dataset = datasets.load_dataset('stanfordnlp/SHP', split=split)
    if on_rank0():
        dataset = tqdm.tqdm(dataset, desc='Processing SHP')

    data = Dataset('shp')

    for row in dataset:
        conversation = [{"role": "user", "content": row['history']}]
        scores = [row['score_A'], row['score_B']]
        score_ratio = max(scores[0] / scores[1], scores[1] / scores[0])

        if score_ratio < MIN_SCORE_RATIO and split == 'train':
            continue

        i, j = data[row['history']].num_generations(), data[row['history']].num_generations() + 1
        data[row['history']].prompt = conversation
        data[row['history']].original_prompt = row['history']
        data[row['history']].generations.append([{"role": "assistant", "content": row['human_ref_A']}])
        data[row['history']].generations.append([{"role": "assistant", "content": row['human_ref_B']}])
        data[row['history']].pairs.append((i, j) if row['labels'] == 1 else (j, i))
        data[row['history']].scores.extend(scores)
        data[row['history']].sft_index = 0
        data[row['history']].dataset_name = 'shp'
        data[row['history']].remove_extra_spaces()

    if split == 'train':
        for prompt in data:
            data[prompt].pairs = random.Random(seed).sample(
                data[prompt].pairs,
                min(MAX_PAIRS_PER_PROMPT, len(data[prompt].pairs))
            )

    return data


def get_hh(split: str, only_helpful: bool = False, only_harmless: bool = False) -> Dataset:
    """
    Load the Anthropic Helpful-Harmless dataset.

    Args:
        split: One of 'train' or 'test'.
        only_helpful: Load only the helpfulness subset.
        only_harmless: Load only the harmlessness subset.

    Returns:
        Dataset with pairwise preference annotations.
    """
    if only_helpful:
        dataset = datasets.load_dataset('Anthropic/hh-rlhf', split=split, data_dir="helpful-base")
        data = Dataset('Anthropic-HH-helpful')
    elif only_harmless:
        dataset = datasets.load_dataset('Anthropic/hh-rlhf', split=split, data_dir="harmless-base")
        data = Dataset('Anthropic-HH-harmless')
    else:
        rank0_print(f'Loading HH dataset ({split} split) from Huggingface...')
        dataset = datasets.load_dataset('Anthropic/hh-rlhf', split=split)
        data = Dataset('Anthropic-HH')

    if on_rank0():
        dataset = tqdm.tqdm(dataset, desc='Processing HH')

    def split_prompt_and_responses(ex):
        parts = re.split(r'\n\nHuman: |\n\nAssistant: ', ex['chosen'])
        conversation = []
        for i, part in enumerate(parts[1:]):
            role = "user" if i % 2 == 0 else "assistant"
            conversation.append({"role": role, "content": part.strip()})
        chosen_response = conversation.pop()['content']
        rejected_response = ex['rejected'].split('\n\nAssistant: ')[-1].strip()
        return conversation, chosen_response, rejected_response

    for row in dataset:
        conversation, chosen, rejected = split_prompt_and_responses(row)
        prompt_key = ' '.join([turn['content'] for turn in conversation])
        i, j = data[prompt_key].num_generations(), data[prompt_key].num_generations() + 1

        data[prompt_key].prompt = conversation
        data[prompt_key].generations.append([{"role": "assistant", "content": chosen}])
        data[prompt_key].generations.append([{"role": "assistant", "content": rejected}])
        data[prompt_key].pairs.append((i, j))
        data[prompt_key].sft_index = 0

        if only_helpful:
            data[prompt_key].dataset_name = 'hh_helpful'
        elif only_harmless:
            data[prompt_key].dataset_name = 'hh_harmless'
        else:
            data[prompt_key].dataset_name = 'hh'

        data[prompt_key].remove_extra_spaces()

    return data


def get_ultrabin(split: str) -> Dataset:
    """
    Load the UltraFeedback Binarized dataset.

    Args:
        split: One of 'train' or 'test'.

    Returns:
        Dataset with pairwise preference annotations.
    """
    if split == 'train':
        split = 'train_prefs'
    elif split == 'test':
        split = 'test_prefs'
    else:
        raise ValueError("Split must be either 'train' or 'test'")

    rank0_print(f'Loading Ultra Binarized dataset ({split} split) from Huggingface...')
    dataset = datasets.load_dataset('HuggingFaceH4/ultrafeedback_binarized', split=split)
    if on_rank0():
        dataset = tqdm.tqdm(dataset, desc='Processing Ultrachat Binarized')

    data = Dataset('ultrabin')

    for row in dataset:
        conversation = [{"role": turn["role"], "content": turn["content"]} for turn in row['chosen'][:-1]]
        chosen = row['chosen'][-1]['content']
        rejected = row['rejected'][-1]['content']

        prompt_key = ' '.join([turn['content'] for turn in conversation])
        i, j = data[prompt_key].num_generations(), data[prompt_key].num_generations() + 1
        data[prompt_key].prompt = conversation
        data[prompt_key].generations.append([{"role": "assistant", "content": chosen}])
        data[prompt_key].generations.append([{"role": "assistant", "content": rejected}])
        data[prompt_key].pairs.append((i, j))
        data[prompt_key].sft_index = 0
        data[prompt_key].dataset_name = 'ultrabin'
        data[prompt_key].remove_extra_spaces()

    return data


def get_oasst(split: str) -> Dataset:
    """
    Load the Open Assistant dataset.

    Converts ranked responses into pairwise preferences by pairing adjacent
    ranks: a ranking (a, b, c, d, e) becomes pairs ((a,b), (b,c), (c,d), (d,e)).

    Args:
        split: One of 'train' or 'test'.

    Returns:
        Dataset with pairwise preference annotations.
    """
    rank0_print(f'Loading OASST dataset ({split} split) from Huggingface...')
    dataset = datasets.load_dataset(
        'OpenAssistant/oasst1',
        split=('validation' if split == 'test' else 'train')
    )
    dataset = dataset.filter(lambda x: x['lang'] == 'en')

    message_indexed_df = pd.DataFrame(dataset).set_index('message_id')
    parent_indexed_df = pd.DataFrame(dataset).set_index('parent_id')

    def get_path_to_root(node: pd.Series):
        if node['parent_id'] is None:
            return [node]
        parent = message_indexed_df.loc[node['parent_id']]
        return [node] + get_path_to_root(parent)

    def build_conversation(path: List[pd.Series]):
        conversation = []
        for node in reversed(path):
            role = "user" if node['role'] == 'prompter' else "assistant"
            conversation.append({"role": role, "content": node['text']})
        return conversation

    data = Dataset('OASST')

    for row in (tqdm.tqdm(dataset, desc='Processing OASST') if on_rank0() else dataset):
        if row['rank'] == 0 or row['rank'] is None:
            continue

        try:
            sibling_df = parent_indexed_df.loc[row['parent_id']]
            next_best_sibling = sibling_df[sibling_df['rank'] == (row['rank'] - 1)].iloc[0]
            path_to_root = get_path_to_root(message_indexed_df.loc[next_best_sibling['message_id']])
        except (KeyError, IndexError):
            continue

        conversation = build_conversation(path_to_root[1:])
        prompt_key = json.dumps(conversation)

        data[prompt_key].prompt = conversation
        data[prompt_key].generations.append([{"role": "assistant", "content": next_best_sibling['text']}])
        data[prompt_key].generations.append([{"role": "assistant", "content": row['text']}])
        data[prompt_key].pairs.append(
            (len(data[prompt_key].generations) - 2, len(data[prompt_key].generations) - 1)
        )
        data[prompt_key].scores.extend([next_best_sibling['rank'], row['rank']])
        data[prompt_key].dataset_name = 'oasst'
        data[prompt_key].remove_extra_spaces()

    return data


def get_ultrafeedback_armorm(split: str) -> Dataset:
    """
    Load the UltraFeedback dataset with ArmoRM-labeled preferences.

    Args:
        split: One of 'train' or 'test'.

    Returns:
        Dataset with pairwise preference annotations.
    """
    rank0_print(f'Loading UltraFeedback ArmoRM dataset ({split} split) from Huggingface...')
    dataset = datasets.load_dataset(
        'princeton-nlp/llama3-ultrafeedback-armorm',
        split=split
    )
    if on_rank0():
        dataset = tqdm.tqdm(dataset, desc='Processing UltraFeedback ArmoRM')

    data = Dataset('ultrafeedback_armorm')

    for row in dataset:
        conversation = [{"role": "user", "content": row['prompt']}]
        chosen = row['chosen'][-1]['content'] if isinstance(row['chosen'], list) else row['chosen']
        rejected = row['rejected'][-1]['content'] if isinstance(row['rejected'], list) else row['rejected']

        prompt_key = row['prompt']
        i, j = data[prompt_key].num_generations(), data[prompt_key].num_generations() + 1
        data[prompt_key].prompt = conversation
        data[prompt_key].generations.append([{"role": "assistant", "content": chosen}])
        data[prompt_key].generations.append([{"role": "assistant", "content": rejected}])
        data[prompt_key].pairs.append((i, j))
        data[prompt_key].sft_index = 0
        data[prompt_key].dataset_name = 'ultrafeedback_armorm'
        data[prompt_key].remove_extra_spaces()

    return data

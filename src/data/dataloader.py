"""
DataLoader for paired preference data.

Handles tokenization, batching, and iteration over pairwise preference datasets
for Bradley-Terry reward model training.
"""

import json
import random
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from . import loaders as data_module
from .dataset import Example, Dataset


class PairedPreferenceDataLoader:
    """
    DataLoader for losses that require pairwise preferences (e.g., Bradley-Terry).

    Iterates over preference pairs, tokenizing chosen and rejected responses and
    yielding batches of consistent size for distributed training.

    Args:
        dataset_names: List of dataset names or paths to load.
        tokenizer: HuggingFace tokenizer instance.
        split: Data split to use ('train' or 'test').
        microbatch_size: Per-device batch size.
        global_batch_size: Total batch size across all devices.
        max_length: Maximum sequence length (prompt + response).
        max_prompt_length: Maximum prompt length.
        max_prompt_count: Maximum number of preference pairs per prompt.
        n_epochs: Number of epochs (mutually exclusive with n_examples).
        n_examples: Number of examples to train on (mutually exclusive with n_epochs).
        num_skip: Number of examples to skip (for checkpoint resumption).
        seed: Random seed.
        process_index: Index of the current process in distributed training.
        num_processes: Total number of processes.
        **kwargs: Additional keyword arguments (ignored).
    """
    def __init__(
        self,
        dataset_names: List[str],
        tokenizer,
        split: str = 'train',
        microbatch_size: int = 1,
        global_batch_size: int = 1,
        max_length: int = 512,
        max_prompt_length: int = 128,
        max_prompt_count: Optional[int] = None,
        n_epochs: Optional[int] = None,
        n_examples: Optional[int] = None,
        num_skip: int = 0,
        seed: int = 0,
        process_index: int = 0,
        num_processes: int = 1,
        **kwargs,
    ):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.tokenizer = tokenizer
        self.process_index = process_index
        self.num_processes = num_processes
        self.split = split
        self.microbatch_size = microbatch_size
        self.global_batch_size = global_batch_size
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.max_prompt_count = max_prompt_count

        assert n_epochs is not None or n_examples is not None, \
            "Must specify either n_epochs or n_examples"
        self.n_epochs = n_epochs
        self.n_examples = n_examples
        self.num_skip = num_skip

        self.full_data: Dict[str, Example] = {}

        for name in dataset_names:
            if process_index == 0:
                print(f"Loading dataset: {name}")

            if hasattr(data_module, f"get_{name}"):
                dataset = getattr(data_module, f"get_{name}")(split)
                self.full_data.update(dataset.data)
            else:
                try:
                    with open(name, 'r') as f:
                        data = json.load(f)
                        if data[0]['type'] == 'pairwise_feedback':
                            dataset = self._load_pairwise_feedback(name, data, split)
                        else:
                            raise IOError("unrecognized data type")
                        self.full_data.update(dataset.data)
                except Exception:
                    raise IOError(
                        f"could not load {name}; neither a local file nor "
                        f"a downloadable dataset supported by data loaders"
                    )

        if process_index == 0:
            print(f"Total prompts loaded: {len(self.full_data)}")

        self.num_training_steps = self.get_num_training_steps()

    @staticmethod
    def _load_pairwise_feedback(path: str, data: List[Dict], split: str) -> Dataset:
        """Load pairwise feedback from a JSON file."""
        dataset = Dataset('pairwise_feedback')
        for item in data:
            if item.get('split', split) != split:
                continue
            prompt_key = str(item['prompt_id'])
            prompt = item['prompt']
            if isinstance(prompt, str):
                prompt = [{"role": "user", "content": prompt}]
            dataset[prompt_key].prompt = prompt
            i = dataset[prompt_key].num_generations()
            dataset[prompt_key].generations.append(
                [{"role": "assistant", "content": item['output_A']}]
            )
            dataset[prompt_key].generations.append(
                [{"role": "assistant", "content": item['output_B']}]
            )
            if item['label'] == 0:
                dataset[prompt_key].pairs.append((i, i + 1))
            else:
                dataset[prompt_key].pairs.append((i + 1, i))
            dataset[prompt_key].dataset_name = 'pairwise_feedback'
        return dataset

    def get_flat_data(self, prompts: List[str]) -> List:
        """Return a flat list of (example, pair) tuples for all prompts."""
        flat_data = []
        for prompt in prompts:
            example = self.full_data[prompt]
            pairs = example.pairs
            if self.max_prompt_count:
                pairs = self.rng.sample(pairs, min(self.max_prompt_count, len(pairs)))
            for pair in pairs:
                flat_data.append((example, pair))
        return flat_data

    def get_process_data(self) -> List:
        """Return the subset of data for the current process."""
        prompts = list(self.full_data.keys())
        flat_data = self.get_flat_data(prompts)

        if self.num_processes == 1:
            usable_size = len(flat_data)
        else:
            usable_size = len(flat_data) // self.global_batch_size * self.global_batch_size

        self.rng.shuffle(flat_data)
        return [
            d for i, d in enumerate(flat_data[:usable_size])
            if i % self.num_processes == self.process_index
        ]

    def tokenize_batch_element(
        self,
        conversation: List[Dict[str, str]],
        generation: List[Dict[str, str]],
        prefix: str = 'target',
    ) -> Dict:
        """
        Tokenize a single batch element (prompt + response).

        Args:
            conversation: Conversation history (list of role/content dicts).
            generation: Response to tokenize (list of role/content dicts).
            prefix: Key prefix for the output ('chosen', 'rejected', etc.).

        Returns:
            Dict with tokenized inputs, attention masks, and labels.
        """
        filter_special = lambda x: [
            t for t in x
            if t not in [
                self.tokenizer.bos_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
            ]
        ]

        # Truncate prompt to max_prompt_length
        total_length = 0
        truncated_idx = len(conversation) - 1
        for i, turn in enumerate(conversation):
            content_token_ids = filter_special(self.tokenizer.encode(turn['content']))
            templated_length = len(
                self.tokenizer.apply_chat_template([turn], tokenize=True, add_generation_prompt=True)
            )
            if total_length + templated_length > self.max_prompt_length:
                turn['content'] = self.tokenizer.decode(
                    content_token_ids[:self.max_prompt_length - (total_length + templated_length)]
                )
                total_length = self.max_prompt_length
                truncated_idx = i
                break
            total_length += templated_length

        conversation = conversation[:truncated_idx + 1]

        # Truncate generation to fit in remaining space
        for i, turn in enumerate(generation):
            content_token_ids = filter_special(self.tokenizer.encode(turn['content']))
            templated_length = len(
                self.tokenizer.apply_chat_template([turn], tokenize=True, add_generation_prompt=False)
            )
            if total_length + templated_length > self.max_length:
                turn['content'] = self.tokenizer.decode(
                    content_token_ids[:self.max_length - (total_length + templated_length)]
                )
                break
            total_length += templated_length

        tokenized_prompt = self.tokenizer.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True
        )
        tokenized_combined = self.tokenizer.apply_chat_template(
            conversation + generation, tokenize=True, add_generation_prompt=False
        )

        batch_element = {
            'prompt': conversation,
            'prompt_input_ids': tokenized_prompt,
            'prompt_attention_mask': [1] * len(tokenized_prompt),
            f'{prefix}_combined_input_ids': tokenized_combined,
            f'{prefix}_combined_attention_mask': [1] * len(tokenized_combined),
        }

        # Labels: mask prompt tokens with -100
        prompt_only = self.tokenizer.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True
        )
        if prompt_only and prompt_only[-1] in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]:
            prompt_only.pop()

        labels = tokenized_combined[:]
        labels[:len(prompt_only)] = [-100] * len(prompt_only)
        batch_element[f'{prefix}_labels'] = labels

        return batch_element

    def collate(self, batch: List[Dict]) -> Dict:
        """
        Collate a list of batch elements into a single padded batch.

        Pads all sequences to consistent lengths for distributed training.
        """
        if self.tokenizer.pad_token_id is None:
            raise ValueError("tokenizer's pad_token_id is not specified")

        padded_batch = {}
        for k in batch[0].keys():
            if k.endswith('_input_ids') or k.endswith('_attention_mask') or k.endswith('_labels'):
                if 'prompt' in k:
                    to_pad = [torch.LongTensor(ex[k][::-1]) for ex in batch]
                else:
                    to_pad = [torch.LongTensor(ex[k]) for ex in batch]

                if k.endswith('_input_ids'):
                    padding_value = self.tokenizer.pad_token_id
                elif k.endswith('_labels'):
                    padding_value = -100
                elif k.endswith('_attention_mask'):
                    padding_value = 0
                else:
                    raise ValueError(f"Unexpected key in batch '{k}'")

                max_len = self.max_prompt_length if 'prompt' in k else self.max_length

                padded_sequences = []
                for seq in to_pad:
                    if len(seq) > max_len:
                        padded_seq = seq[:max_len]
                    else:
                        padding_size = max_len - len(seq)
                        padding = torch.full((padding_size,), padding_value, dtype=seq.dtype)
                        padded_seq = torch.cat([seq, padding])
                    padded_sequences.append(padded_seq)

                padded_batch[k] = torch.stack(padded_sequences)
                if 'prompt' in k:
                    padded_batch[k] = padded_batch[k].flip(dims=[1])
            else:
                padded_batch[k] = [ex[k] for ex in batch]

        return padded_batch

    def __iter__(self):
        """Iterate over preference pairs, yielding collated microbatches."""
        epoch_idx = 0
        example_idx = 0
        done = False

        while True:
            if done:
                break
            batch = []

            for example, (i, j) in self.get_process_data():
                if self.num_skip > 0:
                    self.num_skip -= self.num_processes
                    continue

                batch_element = {}
                batch_element.update(
                    self.tokenize_batch_element(example.prompt, example.generations[i], prefix='chosen')
                )
                batch_element.update(
                    self.tokenize_batch_element(example.prompt, example.generations[j], prefix='rejected')
                )
                batch_element['prompt_id'] = example.prompt_id
                batch.append(batch_element)

                if len(batch) >= self.microbatch_size:
                    example_idx += len(batch) * self.num_processes
                    yield self.collate(batch)
                    batch = []

                    if self.n_examples is not None and example_idx >= self.n_examples:
                        print(f'Finished {example_idx} examples on {self.split} split')
                        done = True
                        break

            if self.num_processes == 1 and batch:
                yield self.collate(batch)
                batch = []

            epoch_idx += 1
            if self.n_epochs is not None and epoch_idx >= self.n_epochs:
                done = True
                break

    def get_num_training_steps(self) -> int:
        """Calculate the total number of training steps."""
        if self.n_examples:
            num_examples = self.n_examples
        else:
            max_count = min(float("inf"), self.max_prompt_count) if self.max_prompt_count else float("inf")
            num_examples = int(
                sum(min(max_count, len(ex.pairs)) for _, ex in self.full_data.items())
            )

        if self.n_epochs is None:
            return num_examples // self.global_batch_size
        return int(num_examples // self.global_batch_size) * self.n_epochs

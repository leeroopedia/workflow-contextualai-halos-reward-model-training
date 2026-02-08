"""
Core data structures for preference datasets.

Defines the Example and Dataset classes used throughout the training pipeline
to represent prompt-response pairs with preference annotations.
"""

import re
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Example:
    """
    A single example in a preference dataset.

    Each example contains a prompt (conversation history), one or more generations
    (responses), and preference annotations indicating which responses are preferred.

    Attributes:
        prompt: List of conversation turns, each with "role" and "content" keys.
        prompt_id: Unique identifier for the prompt (auto-generated from content).
        generations: List of responses, where each response is a list of turns.
        sft_index: Index of the generation to use for supervised fine-tuning.
        scores: Numeric scores for each generation.
        pairs: Pairwise preferences as (preferred_idx, dispreferred_idx) tuples.
        desirable: Boolean flags indicating whether each generation is desirable.
        dataset_name: Name of the source dataset.
        original_prompt: Unformatted prompt text (used for evaluation).
    """
    prompt: List = field(default_factory=list)
    prompt_id: int = -1
    generations: List = field(default_factory=list)
    sft_index: int = -1
    scores: List[float] = field(default_factory=list)
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    desirable: List[bool] = field(default_factory=list)
    dataset_name: str = ''
    original_prompt: str = ''

    def __setattr__(self, name: str, value) -> None:
        """Auto-generate prompt_id when prompt is set."""
        if name == 'prompt' and value is not None:
            content = ''
            for turn in value:
                if "role" not in turn:
                    raise ValueError("every turn in an example must have a 'role' field")
                if "content" not in turn:
                    raise ValueError("every turn in an example must have a 'content' field")
                content = content + turn['content']

            self.prompt_id = hashlib.sha256(content.encode()).hexdigest()

        super().__setattr__(name, value)

    def __getitem__(self, key: str):
        """Allow dictionary-style access to attributes."""
        if hasattr(self, key):
            return getattr(self, key)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{key}'")

    def num_generations(self) -> int:
        """Return the number of generations for this example."""
        return len(self.generations)

    def remove_extra_spaces(self) -> None:
        """Normalize whitespace in prompt and generations."""
        def clean(text: str) -> str:
            return re.sub(r'[ \t]{2,}', ' ', text)

        for turn in self.prompt:
            turn['content'] = clean(turn['content'])

        for x in self.generations:
            for turn in x:
                turn["content"] = clean(turn["content"])


class Dataset:
    """
    A collection of Example instances, indexed by prompt key.

    Provides dictionary-like access to examples, where each unique prompt
    maps to an Example containing all its generations and preference pairs.
    """
    def __init__(self, name: str):
        self.name = name
        self.data: Dict[str, Example] = defaultdict(Example)

    def __setitem__(self, key: str, value: Example) -> None:
        if not isinstance(value, Example):
            raise ValueError("value must be an Example")
        self.data[key] = value

    def __getitem__(self, key: str) -> Example:
        return self.data[key]

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self):
        return iter(self.data)

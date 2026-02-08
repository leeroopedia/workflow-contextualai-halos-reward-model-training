"""
AutoModelForBradleyTerry: a classification head wrapper for reward modeling.

Wraps HuggingFace's AutoModelForSequenceClassification to enforce binary
classification (num_labels=2), producing reward scores that can be used
in the Bradley-Terry preference framework.
"""

from typing import Optional, Union

import torch
from transformers import AutoModelForSequenceClassification, PreTrainedModel


class AutoModelForBradleyTerry(AutoModelForSequenceClassification):
    """
    A wrapper around AutoModelForSequenceClassification for Bradley-Terry reward modeling.

    Forces num_labels=2 so the model outputs two logits per input: one for the
    "low reward" class and one for the "high reward" class. The second logit
    (index 1) is used as the scalar reward score.
    """

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, PreTrainedModel],
        *model_args,
        **kwargs,
    ) -> PreTrainedModel:
        """
        Load a pretrained model with a binary classification head.

        Overrides the base method to ensure num_labels=2 regardless of the
        original model's configuration.

        Args:
            pretrained_model_name_or_path: HuggingFace model ID or local path.
            *model_args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            Model instance with a 2-class classification head.
        """
        kwargs['num_labels'] = 2

        if 'config' in kwargs and hasattr(kwargs['config'], 'num_labels'):
            kwargs['config'].num_labels = 2

        model = super().from_pretrained(
            pretrained_model_name_or_path, *model_args, **kwargs
        )

        if not hasattr(model.config, "pad_token_id") or model.config.pad_token_id is None:
            model.config.pad_token_id = model.config.eos_token_id

        return model

    def save_pretrained(
        self,
        save_directory: str,
        is_main_process: bool = True,
        state_dict: Optional[dict] = None,
        save_function: callable = torch.save,
        **kwargs,
    ):
        """
        Save model ensuring num_labels=2 is preserved in the config.

        Args:
            save_directory: Directory to save the model to.
            is_main_process: Whether this is the main process.
            state_dict: Optional state dict to save.
            save_function: Function to use for saving tensors.
            **kwargs: Additional keyword arguments.
        """
        self.config.num_labels = 2

        if not hasattr(self.config, "pad_token_id") or self.config.pad_token_id is None:
            self.config.pad_token_id = self.config.eos_token_id

        return super().save_pretrained(
            save_directory,
            is_main_process=is_main_process,
            state_dict=state_dict,
            save_function=save_function,
            **kwargs,
        )

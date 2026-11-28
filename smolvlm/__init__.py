"""Local, editable copy of SmolVLM (from transformers 5.22.1, Apache-2.0).

Edit modeling_smolvlm.py to change the architecture; load it with
    from smolvlm import SmolVLMForConditionalGeneration
    model = SmolVLMForConditionalGeneration.from_pretrained("HuggingFaceTB/SmolVLM-500M-Instruct")
The pretrained weights load into it unchanged as long as parameter names are kept.
"""
from .configuration_smolvlm import SmolVLMConfig, SmolVLMVisionConfig
from .modeling_smolvlm import (
    SmolVLMForConditionalGeneration,
    SmolVLMModel,
    SmolVLMPreTrainedModel,
    SmolVLMVisionTransformer,
)
from .processing_smolvlm import SmolVLMProcessor

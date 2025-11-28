# model_deepseek.py

import torch
import torch.nn as nn

from config_deepseek import DeepSeekConfig
from deepseek_layers import DeepSeekDecoder


class DeepSeekBackbone(nn.Module):
    """
    DeepSeek-style Transformer with MLA + MoE.
    No gradient checkpointing (to avoid MoE routing mismatch).
    """

    def __init__(self, config: DeepSeekConfig):
        super().__init__()

        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        self.layers = nn.ModuleList([
            DeepSeekDecoder(config) for _ in range(config.num_hidden_layers)
        ])

        self.norm = nn.LayerNorm(config.hidden_size)

    def forward(self, input_ids, attention_mask):
        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)

        # Plain forward through all decoder layers
        for layer in self.layers:
            hidden_states, = layer(hidden_states, attention_mask)

        # Final norm
        hidden_states = self.norm(hidden_states)

        return (hidden_states,)


class DeepSeekSmolLM(nn.Module):
    """
    Full DeepSeek-SmolLM2 causal LM:
      Backbone + LM head with tied embeddings.
    """
    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.config = config

        self.model = DeepSeekBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie token embeddings
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, attention_mask):
        hidden_states, = self.model(input_ids, attention_mask)
        logits = self.lm_head(hidden_states)
        return {"logits": logits}

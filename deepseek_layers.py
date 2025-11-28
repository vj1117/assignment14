# deepseek_layers.py
import torch
from torch import nn

from layers import RMSNorm
from deepseek_attention import MLAAttention
from deepseek_moe import DeepSeekMoE


class DeepSeekDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.self_attn = MLAAttention(config)
        self.moe = DeepSeekMoE(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            num_experts=config.num_experts,
            num_shared_experts=config.num_shared_experts,
            top_k=config.moe_top_k,
        )

        self.pre_attn_rmsnorm = RMSNorm(config.hidden_size, eps=1e-5)
        self.pre_mlp_rmsnorm = RMSNorm(config.hidden_size, eps=1e-5)

    def forward(self, hidden_states, attention_mask=None):
        """
        hidden_states: (B, T, C)
        attention_mask: ignored other than causal (we build it here)
        """
        B, T, _ = hidden_states.shape

        # ----- Attention block -----
        residual = hidden_states
        hidden_states = self.pre_attn_rmsnorm(hidden_states)

        # causal mask: (1, 1, T, T)
        causal = torch.triu(
            torch.full((T, T), float("-inf"), device=hidden_states.device),
            diagonal=1,
        ).view(1, 1, T, T)

        attn_out = self.self_attn(hidden_states, attention_mask=causal)
        hidden_states = residual + attn_out

        # ----- MoE block -----
        residual = hidden_states
        hidden_states = self.pre_mlp_rmsnorm(hidden_states)
        hidden_states = self.moe(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states,

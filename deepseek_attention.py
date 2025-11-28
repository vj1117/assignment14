# deepseek_attention.py
import math
import torch
from torch import nn

from attention import apply_rotary_pos_emb, repeat_kv, RotaryEmbedder


class MLAAttention(nn.Module):
    """
    Simplified Multi-head Latent Attention (MLA):

    - Queries: full hidden_size, standard per-head projection.
    - Keys/Values: go through lower-dimensional latent space and are then
      projected to KV heads.

    This keeps parameter count manageable while mimicking DeepSeek MLA.
    """
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.kv_heads = config.kv_heads
        self.latent_dim = config.latent_dim
        self.rope_theta = 10000.0

        # Q projection
        self.W_query = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)

        # Latent representation for KV
        self.W_latent = nn.Linear(self.hidden_size, self.latent_dim, bias=False)
        self.W_k_from_latent = nn.Linear(self.latent_dim, self.kv_heads * self.head_dim, bias=False)
        self.W_v_from_latent = nn.Linear(self.latent_dim, self.kv_heads * self.head_dim, bias=False)

        self.W_output = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedder(dim=self.head_dim, base=self.rope_theta)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None):
        # hidden_states: (B, T, C)
        B, T, _ = hidden_states.size()

        # Queries
        q = self.W_query(hidden_states)   # (B, T, H * D)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)

        # Latent for K,V
        latent = self.W_latent(hidden_states)  # (B, T, L)
        k_raw = self.W_k_from_latent(latent)   # (B, T, kvH*D)
        v_raw = self.W_v_from_latent(latent)

        k = k_raw.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)  # (B, kvH, T, D)
        v = v_raw.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        # Rotary
        cos, sin = self.rotary_emb(q)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Expand KV heads to full heads
        kv_groups = self.num_heads // self.kv_heads
        k = repeat_kv(k, kv_groups)  # (B, H, T, D)
        v = repeat_kv(v, kv_groups)  # (B, H, T, D)

        # Attention
        attn_scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)  # (B, H, T, T)
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask

        attn_weights = nn.functional.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)  # (B, H, T, D)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, self.hidden_size)
        attn_output = self.W_output(attn_output)

        return attn_output

# deepseek_moe.py
import torch
from torch import nn
import torch.nn.functional as F


class DeepSeekExpertLayer(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DeepSeekMoE(nn.Module):
    """
    DeepSeek-style MoE with:
      - shared experts (always applied)
      - routed experts (top-k per token)
      - loss-less load balancing via routing_bias updates (no aux loss)
    """
    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_experts=8,
        num_shared_experts=1,
        top_k=2,
    ):
        super().__init__()
        assert num_shared_experts >= 1
        assert num_experts > num_shared_experts
        assert top_k >= 1

        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.num_routed_experts = num_experts - num_shared_experts
        self.top_k = top_k
        self.hidden_size = hidden_size

        # Shared experts
        self.shared_experts = nn.ModuleList(
            [DeepSeekExpertLayer(hidden_size, intermediate_size) for _ in range(self.num_shared_experts)]
        )

        # Routed experts
        self.routed_experts = nn.ModuleList(
            [DeepSeekExpertLayer(hidden_size, intermediate_size) for _ in range(self.num_routed_experts)]
        )

        # Router
        self.router = nn.Linear(hidden_size, self.num_routed_experts, bias=False)
        self.routing_bias = nn.Parameter(torch.zeros(self.num_routed_experts))

    def update_bias_terms(self, expert_load: torch.Tensor):
        """
        expert_load: (num_routed_experts,), sum ~= 1
        Implements the "loss-less" bias update:
          target_load = 1/N
          load_diff   = expert_load - target_load
          update_rate = 0.1 * |load_diff|
          routing_bias -= update_rate * load_diff
        """
        with torch.no_grad():
            target_load = 1.0 / float(self.num_routed_experts)
            load_diff = expert_load - target_load
            update_rate = 0.1 * torch.abs(load_diff)
            self.routing_bias.data -= update_rate * load_diff

    def forward(self, x):
        """
        x: (B, T, H)
        returns: (B, T, H)
        """
        B, T, H = x.shape
        N = B * T
        x_flat = x.reshape(N, H)

        # ----- Shared experts -----
        shared_output = sum(expert(x_flat) for expert in self.shared_experts)
        if self.num_shared_experts > 1:
            shared_output = shared_output / self.num_shared_experts  # average
        shared_output = shared_output.view(B, T, H)

        # ----- Router -----
        routing_logits = self.router(x_flat) + self.routing_bias  # (N, E_routed)
        routing_probs = torch.sigmoid(routing_logits)

        # top-k per token
        scores, indices = torch.topk(routing_probs, self.top_k, dim=-1)  # both (N, K)
        scores = scores / scores.sum(dim=-1, keepdim=True)               # normalize

        # ----- Compute expert loads & update bias (loss-less) -----
        with torch.no_grad():
            expert_load = torch.zeros(self.num_routed_experts, device=x.device)
            # count how many (token, k) pairs pick each expert
            for k in range(self.top_k):
                expert_indices_k = indices[:, k]  # (N,)
                expert_load += torch.bincount(
                    expert_indices_k,
                    minlength=self.num_routed_experts
                ).float()
            expert_load = expert_load / (N * self.top_k + 1e-6)
            self.update_bias_terms(expert_load)

        # ----- Routed experts -----
        combined_output_flat = torch.zeros_like(x_flat)  # (N, H)

        for k in range(self.top_k):
            expert_indices_k = indices[:, k]   # (N,)
            expert_scores_k = scores[:, k]     # (N,)

            for i in range(self.num_routed_experts):
                mask = (expert_indices_k == i)
                if not mask.any():
                    continue
                expert_input = x_flat[mask]                    # (N_i, H)
                expert_output = self.routed_experts[i](expert_input)  # (N_i, H)
                combined_output_flat[mask] += expert_output * expert_scores_k[mask].unsqueeze(-1)

        combined_output = combined_output_flat.view(B, T, H)

        # ----- Shared + Routed -----
        final_output = shared_output + combined_output
        return final_output

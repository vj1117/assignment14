# config_deepseek.py

class DeepSeekConfig:
    # same base as SmolLM2
    vocab_size = 49152
    hidden_size = 576
    intermediate_size = 1536
    num_hidden_layers = 30
    num_heads = 9
    kv_heads = 3

    # MLA / MoE stuff
    latent_dim = 128              # MLA latent size
    num_experts = 8               # total experts
    num_shared_experts = 1        # DeepSeek has shared + routed experts
    moe_top_k = 2                 # top-k routed experts
    moe_intermediate_size = 1536  # per-expert hidden

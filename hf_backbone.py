"""Standard Hugging Face GPT-2 decoder blocks over time-major hourglass stacks."""
import torch
from torch import nn
from transformers import GPT2Config
from transformers.models.gpt2.modeling_gpt2 import GPT2Block


class StepKV:
    """Translate HF's cache update into one write to each hourglass buffer."""

    def __init__(self, state, name, slot):
        self.keys = state['k'][name]
        self.values = state['v'][name]
        self.slot = slot

    def update(self, key, value, layer_idx, cache_kwargs):
        keys, values = self.keys[layer_idx], self.values[layer_idx]
        keys[self.slot].copy_(key.squeeze(2))
        values[self.slot].copy_(value.squeeze(2))
        end = self.slot + 1
        return keys[:end].permute(1, 2, 0, 3), values[:end].permute(1, 2, 0, 3)


class GPT2Stacks(nn.Module):
    def __init__(self, n_head, d_model, d_head, d_inner, dropout, dropatt,
                 activation, attention, max_tokens):
        super().__init__()
        if d_model != n_head * d_head:
            raise ValueError("GPT-2 requires d_model == n_head * d_head")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        # A coarse stack can contain a learned null and one close for every token.
        self.config = GPT2Config(n_embd=d_model, n_head=n_head, n_inner=d_inner,
                                 n_positions=max_tokens + 1, activation_function=activation,
                                 attn_pdrop=dropatt, resid_pdrop=dropout,
                                 attn_implementation=attention)
        self.positions = nn.Embedding(self.config.n_positions, d_model)
        nn.init.normal_(self.positions.weight, std=self.config.initializer_range)

    def make_layers(self, count):
        return nn.ModuleList(GPT2Block(self.config, layer_idx=i) for i in range(count))

    def run(self, x, layers, positions, mask=None, cache=None):
        if not layers:
            return x
        hidden = x.transpose(0, 1) + self.positions(positions)
        for layer in layers:
            hidden = layer(hidden, attention_mask=mask, past_key_values=cache)[0]
        return hidden.transpose(0, 1)

    def prefix(self, x, layers):
        positions = torch.arange(x.size(0), device=x.device)
        return self.run(x, layers, positions)

    def step(self, x, layers, state, name, slot):
        valid = state['valid'][name][:slot + 1].T
        positions = (valid.long().sum(1, keepdim=True) - 1).clamp_min(0)
        mask = x.new_zeros(valid.shape).masked_fill_(~valid, float('-inf'))
        mask[:, -1] = 0  # Inactive queries stay finite. Their saved slots remain invalid.
        return self.run(x, layers, positions, mask[:, None, None, :], StepKV(state, name, slot))

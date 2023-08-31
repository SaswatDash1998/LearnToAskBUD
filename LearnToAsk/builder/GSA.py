import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class Gated_Attention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob=0.2, ctx_dim=None):
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, num_attention_heads))
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        if ctx_dim is None: ctx_dim = hidden_size
        self.query = nn.Linear(self.hidden_size, self.all_head_size)
        self.key = nn.Linear(ctx_dim, self.all_head_size)
        self.value = nn.Linear(ctx_dim, self.all_head_size)
        self.dropout = nn.Dropout(attention_probs_dropout_prob)

        self.linear = nn.Linear(self.hidden_size, self.all_head_size)
        self.sigma = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def gated_product(self, k, q, attention_mask):

        fc_k = self.key(k)
        fc_q = self.query(q)

        gate_1 = fc_k * fc_q
        fc_gate = self.linear(gate_1)
        sig = self.sigma(fc_gate)

        k_sig = fc_k * sig
        q_sig = fc_q * sig
        q_sig_t = self.transpose_for_scores(q_sig)
        k_sig_t = self.transpose_for_scores(k_sig)
        attention_scores = torch.matmul(q_sig_t, k_sig_t.transpose(-1, -2)) / math.sqrt(k_sig.shape[1])

        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        soft = self.softmax(attention_scores)

        return soft

    def forward(self, hidden_states, context, attention_mask=None):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(context)
        mixed_value_layer = self.value(context)

        gated_output = self.gated_product(mixed_query_layer, mixed_key_layer, attention_mask)

        value_layer = self.transpose_for_scores(mixed_value_layer)
        
        context_layer = torch.matmul(gated_output, value_layer)
        context_layer = context_layer / math.sqrt(self.attention_head_size)
        context_layer = self.dropout(context_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        
        return context_layer

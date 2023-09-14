import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GatedAttention(nn.Module):
    """
    Class description
    """
    def __init__(
        self, 
        hidden_size: int, 
        num_attention_heads: int, 
        attention_probs_dropout_prob: float = 0.2, 
        ctx_dim: int | None = None # TODO: confirm type
    ):
        """
        Args:
            hidden_size (int):
            num_attention_heads (int):
            attention_probs_dropout_prob (float):
            ctx_dim (int | None):
        """
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, num_attention_heads))
        self.hidden_size: int = hidden_size
        self.num_attention_heads: int = num_attention_heads
        self.attention_head_size: int = int(hidden_size / num_attention_heads)
        self.all_head_size: int = self.num_attention_heads * self.attention_head_size

        # if ctx_dim is None: ctx_dim = hidden_size
        ctx_dim = hidden_size
        self.query: nn.Linear = nn.Linear(self.hidden_size, self.all_head_size)
        self.key: nn.Linear = nn.Linear(ctx_dim, self.all_head_size)
        self.value: nn.Linear = nn.Linear(ctx_dim, self.all_head_size)
        self.dropout: nn.Dropout = nn.Dropout(attention_probs_dropout_prob)
        self.key_new: nn.Linear = nn.Linear(self.all_head_size, self.all_head_size)

        self.linear: nn.Linear = nn.Linear(self.hidden_size, self.all_head_size)
        self.sigma: nn.Sigmoid = nn.Sigmoid()
        self.softmax: nn.Softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """
        Description

        Args:
            x (torch.Tensor):

        Returns:
            torch.Tensor:
        """
        new_x_shape = (
            x.size()[:-1] + 
            (self.num_attention_heads, self.attention_head_size)
        )
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def gated_product(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        attention_mask: torch.Tensor | None, 
        cross: bool = False
    ) -> torch.Tensor:
        """
        Description

        Args:
            q (torch.Tensor):
            k (torch.Tensor):
            attention_mask (torch.Tensor | None):
            cross (bool):

        Returns:
            torch.Tensor:
        """
        fc_k: torch.Tensor = self.key_new(k)
        fc_q: torch.Tensor = self.query(q)

        gate_1: torch.Tensor = fc_k * fc_q

        fc_gate: torch.Tensor = self.linear(gate_1)
        sig: torch.Tensor = self.sigma(fc_gate)

        k_sig: torch.Tensor = fc_k * sig
        q_sig: torch.Tensor = fc_q * sig
        q_sig_t: torch.Tensor = self.transpose_for_scores(q_sig)
        k_sig_t: torch.Tensor = self.transpose_for_scores(k_sig)
        attention_scores: torch.Tensor = (
            torch.matmul(q_sig_t, k_sig_t.transpose(-1, -2)) / 
            math.sqrt(self.attention_head_size)
        )

        if attention_mask is not None:
            if cross is False:
                attention_scores = attention_scores + attention_mask
            else:
                zeros: torch.Tensor = torch.zeros(
                    attention_mask.shape[0], 
                    attention_mask.shape[1], 
                    attention_mask.shape[2], 100
                )
                attention_mask: torch.Tensor = torch.cat(
                    (zeros.to(device), attention_mask), dim=3
                )
                attention_scores = attention_scores + attention_mask

        soft: torch.Tensor = self.softmax(attention_scores)

        return soft

    def forward(
        self, 
        hidden_states: int, # TODO: confirm type
        context, # TODO: confirm type
        attention_mask: torch.Tensor | None = None, 
        cross: bool = False
    ) -> torch.Tensor:
        """
        Description

        Args:
            hidden_states:
            context: 
            attention_mask:
            cross (bool):

        Returns:
            torch.Tensor:
        """
        mixed_query_layer: torch.Tensor = self.query(hidden_states)
        mixed_key_layer: torch.Tensor = self.key(context)
        mixed_value_layer: torch.Tensor = self.value(context)

        gated_output: torch.Tensor = self.gated_product(
            mixed_query_layer, mixed_key_layer, attention_mask, cross
        )

        value_layer: torch.Tensor = self.transpose_for_scores(mixed_value_layer)

        context_layer: torch.Tensor = torch.matmul(gated_output, value_layer)
        context_layer: torch.Tensor = (
            context_layer / math.sqrt(self.attention_head_size)
        )
        context_layer: torch.Tensor = self.dropout(context_layer)
        context_layer: torch.Tensor = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer: torch.Tensor = context_layer.view(*new_context_layer_shape)
        
        return context_layer
    
    
class FeedForwardLayer(nn.Module):
    """
    Class description
    """
    def __init__(self, hidden_size: int, hidden_dropout_prob: float):
        """
        Args:
            hidden_size (int):
            hidden_dropout_prob (float):
        """
        super(FeedForwardLayer, self).__init__()
        self.dense: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm: nn.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout: nn.Dropout = nn.Dropout(hidden_dropout_prob)

    def forward(
        self, 
        hidden_states: torch.Tensor, 
        input_tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Description

        Args:
            hidden_states (torch.Tensor): output of attention module
            input_tensor (torch.Tensor): input of attention module

        Returns:
            torch.Tensor:
        """
        hidden_states: torch.Tensor = self.dense(hidden_states)
        hidden_states: torch.Tensor = self.dropout(hidden_states)
        hidden_states: torch.Tensor = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states

    
class CrossGatedLayer(nn.Module):
    """
    Class description
    """
    def __init__(
        self, 
        hidden_size: int, 
        num_attention_heads: int, 
        attention_probs_dropout_prob: float = 0.1, 
        ctx_dim: tuple | None = None, #TODO: confirm type
        hidden_dropout_prob: float = 0.1
    ):
        """
        Args:
            hidden_size (int):
            num_attention_heads (int):
            attention_probs_dropout_prob (float):
            ctx_dim (tuple | None):
            hidden_dropout_prob (float):
        """
        super(CrossGatedLayer,self).__init__()
        self.cross_attn: GatedAttention = GatedAttention(
            hidden_size, num_attention_heads, attention_probs_dropout_prob
        )
        self.ffn: FeedForwardLayer = FeedForwardLayer(
            hidden_size, hidden_dropout_prob
        )
        self.linear_ctx: nn.Linear = nn.Linear(ctx_dim,hidden_size)
        self.linear_inp: nn.Linear = nn.Linear(hidden_size,hidden_size)

    def forward(
        self, 
        input_tensor: torch.Tensor, 
        ctx_tensor: torch.Tensor, 
        ctx_att_mask: None = None
    ) -> torch.Tensor:
        """
        Description

        Args:
            input_tensor ():
            ctx_tensor ():
            ctx_att_mask ():

        Returns:
            torch.Tensor
        """
        input_tensor: torch.Tensor = self.linear_inp(input_tensor)
        ctx_tensor: torch.Tensor = self.linear_ctx(ctx_tensor)
        # multi modal tensor definition
        multi_tensor: torch.Tensor = torch.cat((input_tensor, ctx_tensor), dim=1)
        output: torch.Tensor = self.cross_attn(
            multi_tensor, multi_tensor, ctx_att_mask, cross=True
        )
        attention_output: torch.Tensor = self.ffn(output, multi_tensor)
        
        return attention_output
    

class SelfGatedLayer(nn.Module):
    """
    Class description
    """
    def __init__(
        self, 
        hidden_size: int, 
        num_attention_heads: int, 
        attention_probs_dropout_prob: float = 0.1, 
        hidden_dropout_prob: float = 0.1
    ):
        """
        hidden_size (int):
        num_attention_heads (int):
        attention_probs_dropout_prob (float):
        hidden_dropout_prob (float):
        """
        super(SelfGatedLayer, self).__init__()
        self.self_attn: GatedAttention = GatedAttention(
            hidden_size, num_attention_heads, attention_probs_dropout_prob
        )
        self.ffn: FeedForwardLayer = FeedForwardLayer(
            hidden_size, hidden_dropout_prob
        )
        self.linear: nn.Linear = nn.Linear(hidden_size,hidden_size)

    def forward(
        self, 
        input_tensor: torch.Tensor, 
        attention_mask: torch.Tensor | None = None # TODO: confirm type
    ):
        """
        Description

        Args:
            input_tensor (torch.Tensor):
            attention_mask (torch.Tensor | None):

        Returns:
            torch.Tensor
        """
        # Self-attention attends to itself, thus keys and querys are the same 
        # as the input tensor
        input_tensor: torch.Tensor = self.linear(input_tensor)
        self_output: torch.Tensor = self.self_attn(
            input_tensor, input_tensor, attention_mask
        )
        attention_output: torch.Tensor = self.ffn(self_output, input_tensor)

        return attention_output

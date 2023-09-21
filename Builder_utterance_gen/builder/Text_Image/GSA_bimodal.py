import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Gated_Attention(nn.Module):
    '''
    Gated attention layer that makes use of either the same tensor or two diff tensors
    to find out the attention scores
    '''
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

        #if ctx_dim is None: ctx_dim = hidden_size
        ctx_dim = hidden_size
        self.query = nn.Linear(self.hidden_size, self.all_head_size)
        self.key = nn.Linear(ctx_dim, self.all_head_size)
        self.value = nn.Linear(ctx_dim, self.all_head_size)
        self.dropout = nn.Dropout(attention_probs_dropout_prob)
        self.key_new = nn.Linear(self.all_head_size, self.all_head_size)

        self.linear = nn.Linear(self.hidden_size, self.all_head_size)
        self.sigma = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def gated_product(self, q, k, attention_mask, cross = False):

        fc_k = self.key_new(k)
        fc_q = self.query(q)


        gate_1 = fc_k * fc_q

        fc_gate =self.linear(gate_1)
        sig = self.sigma(fc_gate)

        k_sig = fc_k * sig
        q_sig = fc_q * sig
        q_sig_t = self.transpose_for_scores(q_sig)
        k_sig_t = self.transpose_for_scores(k_sig)
        attention_scores = torch.matmul(q_sig_t, k_sig_t.transpose(-1, -2)) / math.sqrt(self.attention_head_size)

        if attention_mask is not None:
            if cross is False:
                attention_scores = attention_scores + attention_mask
            else:
                zeros = torch.zeros(attention_mask.shape[0], attention_mask.shape[1], attention_mask.shape[2], 100)
                attention_mask = torch.cat((zeros.to(device), attention_mask), dim=3)
                attention_scores = attention_scores + attention_mask

        soft = self.softmax(attention_scores)

        return soft

    def forward(self, hidden_states, context, attention_mask=None, cross = False):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(context)
        mixed_value_layer = self.value(context)

        gated_output = self.gated_product(mixed_query_layer, mixed_key_layer, attention_mask, cross)

        value_layer = self.transpose_for_scores(mixed_value_layer)

        context_layer = torch.matmul(gated_output, value_layer)
        context_layer = context_layer / math.sqrt(self.attention_head_size)
        context_layer = self.dropout(context_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        
        return context_layer
    
    
class FeedForwardLayer(nn.Module):
    def __init__(self, hidden_size, hidden_dropout_prob):
        super(FeedForwardLayer, self).__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        """
        hidden_states: output of attention module
        input_tensor: input of attention module
        """
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        
        weights =  self.dense.weight
        return hidden_states, weights

    
class CrossGatedLayer(nn.Module):
    '''
    Attention layer that takes into account text and image modalities both
    '''
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob=0.1, ctx_dim=None, hidden_dropout_prob=0.1):
        super(CrossGatedLayer,self).__init__()
        self.cross_attn =Gated_Attention(hidden_size, num_attention_heads, attention_probs_dropout_prob)
        self.ffn = FeedForwardLayer(hidden_size, hidden_dropout_prob)
        self.linear_ctx = nn.Linear(ctx_dim,hidden_size)
        self.linear_inp = nn.Linear(hidden_size,hidden_size)

    def forward(self, input_tensor, ctx_tensor, ctx_att_mask=None):
        
        input_tensor = self.linear_inp(input_tensor)
        ctx_tensor = self.linear_ctx(ctx_tensor)
        multi_tensor = torch.cat((input_tensor, ctx_tensor), dim=1) #multi modal tensor defination
        output = self.cross_attn(multi_tensor, multi_tensor, ctx_att_mask,cross = True)
        attention_output, weights = self.ffn(output, multi_tensor)
        return attention_output, weights
    
class SelfGatedLayer(nn.Module):
    '''
    Attention layer that takes a single modality 
    '''
    def __init__(self, hidden_size, num_attention_heads, attention_probs_dropout_prob=0.1, hidden_dropout_prob=0.1):
        super(SelfGatedLayer, self).__init__()
        self.self_attn = Gated_Attention(hidden_size, num_attention_heads, attention_probs_dropout_prob)
        self.ffn = FeedForwardLayer(hidden_size, hidden_dropout_prob)
        self.linear = nn.Linear(hidden_size,hidden_size)

    def forward(self, input_tensor, attention_mask=None):
        # Self attention attends to itself, thus keys and querys are the same (input_tensor).
        input_tensor = self.linear(input_tensor)
        self_output = self.self_attn(input_tensor, input_tensor, attention_mask)
        attention_output, weights = self.ffn(self_output, input_tensor)
        return attention_output, weights
 


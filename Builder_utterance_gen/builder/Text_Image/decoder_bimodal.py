import math
import torch, sys
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from .GSA_bimodal import Gated_Attention, CrossGatedLayer, SelfGatedLayer


class Decoder_B(nn.Module):
    '''
    Takes the decoder inputs(next utterance inputs) as well as encoder hidden 
    states and makes a prediction of a tensor with decoder_vocab.num_tokens size
    which is then reverse engineered in test.py for text generation.
    '''
    def __init__(self,vocabulary, config):
        super(Decoder_B, self).__init__()
        
        self.train_embeddings = config['decode_seq']['train_embeddings']
        self.embed = vocabulary.word_embeddings
        if self.train_embeddings:
            self.embed.weight.requires_grad = True
            
        self.nonlinearity = nn.ReLU()
        self.output_size = vocabulary.num_tokens
        
        self.final_embedding_size = vocabulary.embed_size
        
        self.rnn_hidden_size = config['decode_seq']['hidden_size']
        self.num_hidden_layers = config['decode_seq']['num_hidden_layers']
        self.dropout = config['decode_seq']['embed_dropout']
        self.train_embeddings = config['decode_seq']['train_embeddings']
        self.bidirectional = True
        self.input_encoding_size = config['decode_seq']['input_encoding_size']
        self.hidden_encoding_size = config['decode_seq']['hidden_encoding_size']
        
        self.attn_hidden_size = config['decode_seq']['attn_hidden_size']
        self.attn_heads = config['decode_seq']['attn_heads']
        self.layers = config['decode_seq']['layers']
        
        
        self.self_attn = nn.ModuleList([SelfGatedLayer(self.attn_hidden_size, self.attn_heads, self.dropout) for _ in range(self.layers+1)])
        
        self.embed_dropout = nn.Dropout(self.dropout)
        self.concat_embedding_size = self.final_embedding_size+self.input_encoding_size
        self.concat_hidden_size = self.rnn_hidden_size+self.hidden_encoding_size

        self.rnn = nn.LSTM(self.concat_embedding_size, self.concat_hidden_size, self.num_hidden_layers, dropout=self.dropout, batch_first=True)
        
        self.out = nn.Linear(self.concat_hidden_size, self.output_size)
        
        self.init_weights()

    def init_weights(self):
        """ Initializes weights of linear layers with Xavier initialization. """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.bias.data.zero_()
                nn.init.xavier_uniform_(m.weight)
        
    def forward(self,decoder_inp, encoder_context, last_hidden, weights):
        
        
        embedded = self.embed(decoder_inp)
        embedded = self.embed_dropout(embedded)
        last_hidden_0 = last_hidden[0]
        last_hidden_1 = last_hidden[1]

        #mixes the grid state encoder hidden state and utterance encoder
        #hidden state to be used as input for LSTM layer here.
        
        last_hidden_0 = last_hidden_0.view(2,300)
        last_hidden_1 = last_hidden_1.view(2,300)
        
        last_hidden_0 = torch.matmul(last_hidden_0, weights)
        last_hidden_1 = torch.matmul(last_hidden_1, weights)
        last_hidden_new = (last_hidden_0.view(2,1,300), last_hidden_1.view(2,1,300))
        
        embedded = torch.einsum('ijk,ijl->ijk',embedded, encoder_context)
        rnn_output, hidden = self.rnn(embedded, last_hidden_new)
        output,_ = self.self_attn[0](rnn_output, attention_mask=None)
        
        output = self.out(output.squeeze(0))      
        return output
        
        
        
        
        
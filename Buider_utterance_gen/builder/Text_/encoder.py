import math
import torch, sys
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from builder.GSA import Gated_Attention, CrossGatedLayer, SelfGatedLayer

class Utterance_encoder(nn.Module):

    def __init__(self, vocabulary, config):
        super(Utterance_encoder, self).__init__()
        # Keep for reference
        self.rnn_hidden_size = config['hidden_size']
        self.num_hidden_layers = config['num_hidden_layers']
        self.dropout = config['embed_dropout']
        self.train_embeddings = config['train_embeddings']
        self.bidirectional = True

        # Define layers
        self.embed = vocabulary.word_embeddings
        if self.train_embeddings:
            self.embed.weight.requires_grad = True


        #self.linear = nn.Linear(vocabulary.embed_size, self.linear_size)

        self.nonlinearity = nn.ReLU()


        self.final_embedding_size = vocabulary.embed_size

        self.embed_dropout = nn.Dropout(self.dropout)
        self.rnn = nn.LSTM(self.final_embedding_size, self.rnn_hidden_size, self.num_hidden_layers, bidirectional=self.bidirectional, batch_first=True)

        # TODO: Generalize to avoid using magic numbers
        self.input_encoding_size = self.rnn_hidden_size # NOTE: even in bidirectional case because we sum forward and backward final hidden states

        self.init_weights()

    def init_weights(self):
        """ Initializes weights of linear layers with Xavier initialization. """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.bias.data.zero_()
                nn.init.xavier_uniform_(m.weight)

    def forward(self, encoder_inputs):
        embedded = self.embed(encoder_inputs)
        batch_size, seq_len, _ = embedded.shape
        embedded = self.embed_dropout(embedded) #[1, 64, 512]  # [1, 1, 300]
        packed = pack_padded_sequence(embedded, [seq_len]*batch_size, batch_first=True)
        out, hidden = self.rnn(packed) # hidden: (num_layers * num_directions, batch, hidden_size)
        # take only last layer's hidden state
        #hidden = hidden.view(self.num_hidden_layers, 2) # (num_layers, num_directions, batch, hidden_size)
        #hidden = hidden[-1] # hidden: (num_directions, batch, hidden_size)

        
        out_p, lens_unpacked = pad_packed_sequence(out, batch_first=True)
        output = out_p.view(batch_size, seq_len, 2 if self.bidirectional else 1 , self.rnn_hidden_size)
        output = torch.mean(output, dim=-2)

        if self.bidirectional:
            def f(hidden):
                """
                    sum final forward and backward hidden states
                    take hidden from something like [2, 1, 100] -> [1, 1, 100]
                """
                return hidden[0].view(-1) + hidden[1].view(-1)


        context = ( f(hidden[0]), f(hidden[1]))
        context = (context[0].view(1, 1, -1), context[1].view(1, 1, -1))
        #print(hidden[0].shape)

        #return EncoderContext(decoder_hidden=hidden, decoder_input_concat=hidden, decoder_hidden_concat=hidden, decoder_input_t0=hidden)
        return output, hidden, context
        
    def flatten_parameters(self):
        self.rnn.flatten_parameters()
        
        
        
class WorldStateEncoderCNN(nn.Module):
    def __init__(self, config):
        super(WorldStateEncoderCNN, self).__init__()
        self.num_conv_layers = config['num_conv_layers']
        self.world_dim = config['world_dim']
        self.kernel_size = config['kernel_size']
        self.input_size = config['world_hidden_size']

        self.conv_layers = []
        for i in range(self.num_conv_layers):
            if i == 0:
                layer = nn.Conv3d(self.world_dim, self.input_size, kernel_size=self.kernel_size, stride=1, padding=1)
            else:
                layer = nn.Conv3d(self.input_size, int(self.input_size/2), kernel_size=1, stride=1, padding=0)
                self.conv_layers.append(layer)
                layer = nn.Conv3d(int(self.input_size/2), self.input_size, kernel_size=self.kernel_size, stride=1, padding=1)
            self.conv_layers.append(layer)
        self.conv_layers = nn.ModuleList(self.conv_layers)
        self.nonlinearity = nn.ReLU()
        self.dropout = nn.Dropout3d(p=0.2)

    def forward(self, world_repr):
        """
        input: [1, 8, 11, 9, 11]
        output: [1, 300, 11, 9, 11]
        """
        for i, conv in enumerate(self.conv_layers): 
            world_repr = self.dropout(self.nonlinearity(conv(world_repr)))
        return world_repr.permute(0, 2, 3, 4, 1).view(-1, 1089, self.input_size)
    
class Encoder(nn.Module):
    def __init__(self, vocabulary, config):
        super(Encoder, self).__init__()
        
        self.world_state_encoder = WorldStateEncoderCNN(config['decoder_config'])
        self.utterance_encoder = Utterance_encoder(vocabulary, config['encoder_config'])
        self.text_hidden_size = config['decoder_config']['text_hidden_size']
        self.text_attn_heads = config['decoder_config']['text_attn_heads']
        self.world_hidden_size = config['decoder_config']['world_hidden_size']
        self.world_attn_heads = config['decoder_config']['world_attn_heads']
        self.text_dropout = config['decoder_config']['text_dropout']
        self.world_dropout = config['decoder_config']['world_dropout']
        self.text_layers = config['decoder_config']['text_layers']
        self.world_layers = config['decoder_config']['world_layers']
        
        self.text_self_attn = nn.ModuleList([SelfGatedLayer(self.text_hidden_size, self.text_attn_heads, self.text_dropout) for _ in range(self.text_layers+1)])
        self.world_self_attn = nn.ModuleList([SelfGatedLayer(self.world_hidden_size+11, self.world_attn_heads, self.world_dropout) for _ in range(self.world_layers+1)])
        #self.world_self_attn = SelfGatedLayer(self.world_hidden_size+11, self.world_attn_heads, self.world_dropout)
        self.cross_attn = nn.ModuleList([CrossGatedLayer(self.text_hidden_size, self.text_attn_heads, self.text_dropout, self.world_hidden_size+11) for _ in range(self.text_layers)])
        
    def forward(self, encoder_inputs, world_repr, last_action, location_mask):
        
        dialogue_repr,hidden, context = self.utterance_encoder(encoder_inputs)
        utter_vec = self.text_self_attn[0](dialogue_repr, attention_mask=None)
        
        batch_size = utter_vec.shape[0]
        if location_mask is not None:
            extended_attention_mask = location_mask.unsqueeze(1).unsqueeze(2)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0 # [batch_size, 1, 1, 1089]
        
        world_repr = self.world_state_encoder(world_repr)
        world_repr = torch.cat((world_repr, last_action.unsqueeze(1).repeat(1, 1089, 1)), dim=2)
        world_repr = self.world_self_attn[0](world_repr, attention_mask=None)

        
        for layer in range(1,self.text_layers):
            encoded_inputs = self.cross_attn[layer](utter_vec, world_repr, ctx_att_mask=extended_attention_mask)
            
        #last_hidden = torch.cat((hidden[0], hidden[1]), dim = 2)
     
        #return encoded_inputs,hidden, last_hidden
        return encoded_inputs,hidden, context
        

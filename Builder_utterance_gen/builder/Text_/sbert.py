from transformers import AutoModel, AutoTokenizer
import torch
import torch.nn as nn

class UtteranceEncoder_SBERT(nn.Module):
    '''
    Uses Sentence transformer to encode prev_utterances
    '''
    def __init__(self, config):
        super(UtteranceEncoder_SBERT, self).__init__()
        self.config = config

        self.model_name = config['model_name']  # Choose an appropriate pre-trained model name
        self.num_hidden_layers = config['num_hidden_layers']
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.rnn_hidden_size = 300
        self.bilstm = nn.LSTM(768, self.rnn_hidden_size,self.num_hidden_layers, batch_first=True, bidirectional=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.linear = nn.Linear(2*self.rnn_hidden_size, self.rnn_hidden_size)

    def forward(self, encoder_inputs):
        encoded_inputs = self.tokenizer(encoder_inputs, padding='max_length', truncation=True, max_length = 100, return_tensors='pt').to(self.device)
        outputs = self.model(**encoded_inputs)
        embeddings = outputs.last_hidden_state  # Use the last hidden state as embeddings
        rnn_output, hidden = self.bilstm(embeddings)
        rnn_output = self.linear(rnn_output)
        
        #if self.bidirectional:
        def f(hidden):
            """
                sum final forward and backward hidden states
                take hidden from something like [2, 1, 300] -> [1, 1, 300]
            """
            return hidden[0].view(-1) + hidden[1].view(-1)


        context = ( f(hidden[0]), f(hidden[1]))
        context = (context[0].view(1, 1, -1), context[1].view(1, 1, -1))
        
        return rnn_output, hidden, context

from transformers import AutoModel, AutoTokenizer
import torch
import torch.nn as nn

class UtteranceEncoder_SBERT(nn.Module):
    def __init__(self, config):
        super(UtteranceEncoder_SBERT, self).__init__()
        self.config = config

        self.model_name = config['model_name']  # Choose an appropriate pre-trained model name
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.rnn_hidden_size = 150
        self.bilstm = nn.LSTM(768, self.rnn_hidden_size, batch_first=True, bidirectional=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, encoder_inputs):
        """
        encoder_inputs: List of strings (utterances)
        """
        encoded_inputs = self.tokenizer(encoder_inputs, padding='max_length', truncation=True, max_length = 100, return_tensors='pt').to(self.device)
        outputs = self.model(**encoded_inputs)
        embeddings = outputs.last_hidden_state  # Use the last hidden state as embeddings
        rnn_output, _ = self.bilstm(embeddings)

        return rnn_output
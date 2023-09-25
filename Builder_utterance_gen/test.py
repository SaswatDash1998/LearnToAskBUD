import os
import json
import argparse 
from tqdm import tqdm
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sys 
import random
from xmlrpc.client import boolean
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from builder.vocab import Vocabulary
from builder.model import Builder
from builder.dataloader import BuilderDataset, RawInputs
from builder.utils_builder import evaluate_metrics
from utils import *
from train import MineCraft

from builder.Text_.encoder import Encoder
from builder.Text_.decoder import Decoder
from builder.Text_Image.encoder_bimodal import Encoder_B
from builder.Text_Image.decoder_bimodal import Decoder_B
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def multinomial_decode(decoder,encoder_context, last_hidden ,decoder_vocab,  max_length = 50):
    '''
    Produces generated sentences that are given as builder utterances
    '''
        
    sentence = [decoder_vocab('<builder>')]
    
    for _ in range(max_length):
        decoder_input = torch.LongTensor([sentence[-1]])

        decoder_output = decoder(
            decoder_input.view(1,-1).to(device), encoder_context, last_hidden
        )
        m = nn.Softmax(dim = -1)
        decoder_output = m(decoder_output)
        sampled_word = torch.multinomial(decoder_output, 1)
        sentence.append(sampled_word.item())
        if sentence[-1] == decoder_vocab('</builder>'):
            break

    return list(map(lambda x: decoder_vocab.idx2word[x], sentence[1:-1]))


def multinomial_decode_b(decoder,encoder_context, last_hidden ,decoder_vocab, weights,  max_length = 50):
    '''
    Same function as but for multimodal model since encoders and decoders are different
    '''
        
    sentence = [decoder_vocab('<builder>')]
    
    for _ in range(max_length):
        decoder_input = torch.LongTensor([sentence[-1]])

        decoder_output = decoder(
            decoder_input.view(1,-1).to(device), encoder_context, last_hidden, weights.to(device)
        )
        m = nn.Softmax(dim = -1)
        decoder_output = m(decoder_output)
        sampled_word = torch.multinomial(decoder_output, 1)
        sentence.append(sampled_word.item())
        if sentence[-1] == decoder_vocab('</builder>'):
            break

    return list(map(lambda x: decoder_vocab.idx2word[x], sentence[1:-1]))
    




def main(args, config):
    testdataset = BuilderDataset(args, split='test', encoder_vocab=None, decoder_vocab = None)
    test_items = testdataset.items
    test_dataset = MineCraft(test_items)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=True)
    
    print('Using {}'.format(device))
    with open(args.encoder_vocab_path, 'rb') as f:
        encoder_vocab = pickle.load(f)
        
    with open(args.decoder_vocab_path, 'rb') as f:
        decoder_vocab = pickle.load(f)

    
    if args.modality == "text":
        encoder = Encoder(encoder_vocab, config).to(device)
        decoder = Decoder(decoder_vocab, config).to(device)
        
    else:
        encoder = Encoder_B(encoder_vocab, config).to(device)
        decoder = Decoder_B(decoder_vocab, config).to(device)
    
    encoder.load_state_dict(torch.load(os.path.join(args.saved_models_path, "encoder.pt")))
    decoder.load_state_dict(torch.load(os.path.join(args.saved_models_path, "decoder.pt")))

    encoder.eval()
    decoder.eval()
    
    test_loss = 0
    generated_utterance = []
    with torch.no_grad():

        for i, data in enumerate(tqdm(test_dataloader)):
            if args.modality == "text":
                dialog, encoder_inputs, decoder_inputs, decoder_outputs, grid_repr_inputs, action_repr_inputs, location_mask = data

                encoded_outs, encoder_context, cnxt = encoder(dialog, encoder_inputs.long().to(device), grid_repr_inputs.squeeze(0).to(device), action_repr_inputs.squeeze(0).to(device), location_mask.squeeze(0).to(device))

                encoder_context_ = cnxt[-1]
                last_hidden = tuple(h.to(device) for h in encoder_context)

                generated_sentences = []

                for i in range(3):
                    generated_sentence = multinomial_decode(decoder.to(device),encoder_context_.to(device), last_hidden, decoder_vocab, max_length = 50)
                    generated_sentences.append(generated_sentence)
                
                #decoder generated builder utterances are stored here
                generated_utterance.append(
                {
                    "ground_truth_utterance": decoder_outputs,
                    "generated_utterance": generated_sentences
                })
                
            else:
                
                encoder_inputs, decoder_inputs, decoder_outputs, grid_repr_inputs, action_repr_inputs, location_mask = data

                encoded_outs, encoder_context, cnxt, weights = encoder(encoder_inputs.long().to(device), grid_repr_inputs.squeeze(0).to(device), action_repr_inputs.squeeze(0).to(device), location_mask.squeeze(0).to(device))

                encoder_context_ = cnxt[-1]
                last_hidden = tuple(h.to(device) for h in encoder_context)

                generated_sentences = []

                for i in range(3):
                    generated_sentence = multinomial_decode_b(decoder.to(device),encoder_context_.to(device), last_hidden, decoder_vocab, weights, max_length = 50)
                    generated_sentences.append(generated_sentence)

                generated_utterance.append(
                {
                    "ground_truth_utterance": decoder_outputs,
                    "generated_utterance": generated_sentences
                })
            
      
                
        lengths = list(map(lambda x: list(map(lambda y: len(y), x["generated_utterance"])), generated_utterance))
        lengths = [j for i in lengths for j in i]
        mean_length = np.mean(lengths)
        std_dev_length = np.std(lengths)

        print("Stats:")

        def wordify_ground_truth_utterance(ground_truth_utterance):
            return list(map(lambda x: list(map(lambda y: decoder_vocab.idx2word[y.item()], x)), ground_truth_utterance))[0][:-1]
        
        reference_corpus = list(map(lambda x: [wordify_ground_truth_utterance(x["ground_truth_utterance"])], generated_utterance))
        translation_corpus = list(map(lambda x: x["generated_utterance"][0], generated_utterance))
        
        sf = SmoothingFunction()
        #computes the bleu scores for the generated utterances
        bleu_1 = corpus_bleu(reference_corpus, translation_corpus, weights = (1,0,0,0), smoothing_function=sf.method1)
        bleu_2 = corpus_bleu(reference_corpus, translation_corpus, weights = (0,1,0,0), smoothing_function=sf.method1)
        bleu_3 = corpus_bleu(reference_corpus, translation_corpus, weights = (0,0,1,0), smoothing_function=sf.method1)
        bleu_4 = corpus_bleu(reference_corpus, translation_corpus, weights = (0,0,0,1), smoothing_function=sf.method1)

        print("Bleu-1:")
        print(bleu_1)
        print("Bleu-2:")
        print(bleu_2)
        print("Bleu-3:")
        print(bleu_3)
        print("Bleu-4:")
        print(bleu_4)

            


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--saved_models_path', type=str, default='./default_path', help='path for saving trained models')
    parser.add_argument('--encoder_vocab_path', type=str, default='../data/vocabulary/glove.42B.300d-lower-1r-speaker-oov_as_unk-all_splits/vocab.pkl')
    parser.add_argument('--decoder_vocab_path', type=str, default='../data/vocabulary/glove.42B.300d-lower-1r-speaker-oov_as_unk-all_splits-builder_only/vocab.pkl', help='path for encoder vocabulary wrapper')
    # Args for dataset
    parser.add_argument('--json_data_dir', type=str, default="./builder_data_with_glove") 
    parser.add_argument('--load_items', default=True)
    parser.add_argument('--config_path', type=str, default='./builder/config.json')
    parser.add_argument('--modality', type=str, default="text") 

    args = parser.parse_args()
    with open(args.config_path, "r") as fp:
        config = json.load(fp)
    main(args, config)
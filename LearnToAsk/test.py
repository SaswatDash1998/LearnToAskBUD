import sys
import os
import json
import argparse 
import random
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from prettytable import PrettyTable
from tensorboardX import SummaryWriter

from builder.vocab import Vocabulary
from builder.model import Builder
from builder.dataloader import BuilderDataset, RawInputs
from builder.utils_builder import evaluate_metrics, computer_acc_each_type
from utils import *
from train import MineCraft

id2action_class = {
    0: 0, 1: 0, 2: 0, 3: 1, 4: 2,
}

def main(args, config):
    batch_size = 50
    if args.task_name == 'learn_to_ask':
        testdataset = BuilderDataset(args, split='test', encoder_vocab=None)
        test_items = testdataset.items
        test_dataset = MineCraft(test_items, task_name='learn_to_ask', mode='test')
        testdataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
    elif args.task_name == 'learn_bin_execute':
        testdataset = BuilderDataset(args, split='test', encoder_vocab=None)
        test_items = testdataset.items
        test_dataset = MineCraft(test_items, task_name='learn_bin_execute', mode='test')
        testdataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
    elif args.task_name == 'learn_to_ask_and_acknowledge':
        testdataset = BuilderDataset(args, split='test', encoder_vocab=None)
        test_items = testdataset.items
        test_dataset = MineCraft(test_items, task_name='learn_to_ask_and_acknowledge', mode='test')
        testdataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
    else:
        pass

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using {}'.format(device))

    with open(args.encoder_vocab_path, 'rb') as f:
        encoder_vocab = pickle.load(f)

    model = Builder(config, vocabulary=encoder_vocab, attn = args.attn).to(device)
    model.load_state_dict(torch.load(os.path.join(args.saved_models_path, "model.pt")))

    model.eval()
    test_loss = 0
    if args.task_name == 'learn_to_ask':
        with torch.no_grad():
            test_total_actions = 0
            test_correct = 0
            predicted_seq = []
            ground_truth_seq = []

            for i, data in enumerate(tqdm(testdataloader)):
                utterance, encoder_inputs, grid_repr_inputs, action_repr_inputs, labels, location_mask = data
                """
                encoder_inputs: [batch_size, max_length]
                grid_repr_inputs: [batch_size, 8, 11, 9, 11]
                action_repr_inputs: [batch_size, 11]
                labels: [batch_size]
                location_mask: [batch_size, 1089]
                """
                loss, action_type_logits = model(utterance, encoder_inputs.long().to(device), grid_repr_inputs.to(device), action_repr_inputs.to(device), labels.long().to(device), args.modality, location_mask.to(device), args.task_name) 
                
                test_loss += loss
                test_correct_batch = (torch.argmax(action_type_logits.cpu(), dim=-1) == labels).sum()
                test_correct += test_correct_batch.item()
                test_total_actions += len(labels)
                predicted_seq.extend(torch.argmax(action_type_logits.cpu(), dim=-1).tolist())
                ground_truth_seq.extend(labels.tolist())
            
            each_type_acc = computer_acc_each_type(predicted_seq, ground_truth_seq, args.task_name)
            test_loss = test_loss / test_total_actions
            test_acc = test_correct / test_total_actions
        
        print('Test | Loss: {}, Acc: {}'.format(test_loss, test_acc))
        print('Acc', each_type_acc)
        print('Type Acc:\n', round(each_type_acc[0][0]/sum(each_type_acc[0]),4), round(each_type_acc[0][1]/sum(each_type_acc[0]),4), round(each_type_acc[0][2]/sum(each_type_acc[0]),4),'\n',\
            round(each_type_acc[1][0]/sum(each_type_acc[1]),4), round(each_type_acc[1][1]/sum(each_type_acc[1]),4), round(each_type_acc[1][2]/sum(each_type_acc[1]),4),'\n',\
            round(each_type_acc[2][0]/sum(each_type_acc[2]),4), round(each_type_acc[2][1]/sum(each_type_acc[2]),4), round(each_type_acc[2][2]/sum(each_type_acc[2]),4))
        
    elif args.task_name == 'learn_bin_execute':
        with torch.no_grad():
            test_total_actions = 0
            test_correct = 0
            predicted_seq = []
            ground_truth_seq = []

            for i, data in enumerate(tqdm(testdataloader)):
                utterance, encoder_inputs, grid_repr_inputs, action_repr_inputs, labels, location_mask = data
                """
                encoder_inputs: [batch_size, max_length]
                grid_repr_inputs: [batch_size, 8, 11, 9, 11]
                action_repr_inputs: [batch_size, 11]
                labels: [batch_size]
                location_mask: [batch_size, 1089]
                """
                loss, action_type_logits = model(utterance, encoder_inputs.long().to(device), grid_repr_inputs.to(device), action_repr_inputs.to(device), labels.long().to(device), args.modality, location_mask.to(device), args.task_name) 
                
                test_loss += loss
                test_correct_batch = (torch.argmax(action_type_logits.cpu(), dim=-1) == labels).sum()
                test_correct += test_correct_batch.item()
                test_total_actions += len(labels)
                predicted_seq.extend(torch.argmax(action_type_logits.cpu(), dim=-1).tolist())
                ground_truth_seq.extend(labels.tolist())
            
            each_type_acc = computer_acc_each_type(predicted_seq, ground_truth_seq, args.task_name)
            test_loss = test_loss / test_total_actions
            test_acc = test_correct / test_total_actions
        
        print('Test | Loss: {}, Acc: {}'.format(test_loss, test_acc))
        print('Acc', each_type_acc)
        print('Type Acc:\n', round(each_type_acc[0][0]/sum(each_type_acc[0]),4), round(each_type_acc[0][1]/sum(each_type_acc[0]),4),     '\n',round(each_type_acc[1][0]/sum(each_type_acc[1]),4), round(each_type_acc[1][1]/sum(each_type_acc[1]),4))
    
    elif args.task_name == 'learn_to_ask_and_acknowledge':
        with torch.no_grad():
            test_total_actions = 0
            test_correct = 0
            predicted_seq = []
            ground_truth_seq = []

            for i, data in enumerate(tqdm(testdataloader)):
                utterance, encoder_inputs, grid_repr_inputs, action_repr_inputs, labels, location_mask = data
                """
                encoder_inputs: [batch_size, max_length]
                grid_repr_inputs: [batch_size, 8, 11, 9, 11]
                action_repr_inputs: [batch_size, 11]
                labels: [batch_size]
                location_mask: [batch_size, 1089]
                """
                loss, action_type_logits = model(utterance, encoder_inputs.long().to(device), grid_repr_inputs.to(device), action_repr_inputs.to(device), labels.long().to(device), args.modality, location_mask.to(device), args.task_name) 
                
                test_loss += loss
                test_correct_batch = (torch.argmax(action_type_logits.cpu(), dim=-1) == labels).sum()
                test_correct += test_correct_batch.item()
                test_total_actions += len(labels)
                predicted_seq.extend(torch.argmax(action_type_logits.cpu(), dim=-1).tolist())
                ground_truth_seq.extend(labels.tolist())
            
            each_type_acc = computer_acc_each_type(predicted_seq, ground_truth_seq, args.task_name)
            test_loss = test_loss / test_total_actions
            test_acc = test_correct / test_total_actions
        
        print('Test | Loss: {}, Acc: {}'.format(test_loss, test_acc))
        print('Acc', each_type_acc)
        print('Type Acc:\n', round(each_type_acc[0][0]/sum(each_type_acc[0]),5), round(each_type_acc[0][1]/sum(each_type_acc[0]),5), round(each_type_acc[0][2]/sum(each_type_acc[0]),5), round(each_type_acc[0][3]/sum(each_type_acc[0]),5),'\n',\
                round(each_type_acc[1][0]/sum(each_type_acc[1]),5), round(each_type_acc[1][1]/sum(each_type_acc[1]),5), round(each_type_acc[1][2]/sum(each_type_acc[1]),5), round(each_type_acc[1][3]/sum(each_type_acc[1]),5),'\n',\
                round(each_type_acc[2][0]/sum(each_type_acc[2]),5), round(each_type_acc[2][1]/sum(each_type_acc[2]),5), round(each_type_acc[2][2]/sum(each_type_acc[2]),5), round(each_type_acc[2][3]/sum(each_type_acc[2]),5),'\n',\
                round(each_type_acc[3][0]/sum(each_type_acc[3]),5), round(each_type_acc[3][1]/sum(each_type_acc[3]),5), round(each_type_acc[3][2]/sum(each_type_acc[3]),5), round(each_type_acc[3][3]/sum(each_type_acc[3]),5))


    else:
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--saved_models_path', type=str, default='./default_path', help='path for saving trained models')
    parser.add_argument('--encoder_vocab_path', type=str, default='../data/vocabulary/glove.42B.300d-lower-1r-speaker-oov_as_unk-all_splits/vocab.pkl')
    # Args for dataset
    parser.add_argument('--json_data_dir', type=str, default="./builder_with_questions_data") 
    parser.add_argument('--task_name', type=str, default="learn_to_ask") 
    parser.add_argument('--load_items', default=True)
    parser.add_argument('--modality', type=str, default="multimodal")
    parser.add_argument('--attn', type=str, default="GSA")

    args = parser.parse_args()
    with open(os.path.join(args.saved_models_path, "config.json"), "r") as fp:
        config = json.load(fp)
    main(args, config)
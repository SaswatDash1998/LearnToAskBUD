import sys
import os
import json
import argparse 
import random
from xmlrpc.client import boolean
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
from builder.utils_builder import display_plots
from utils import *
from builder.Text_.encoder import Encoder
from builder.Text_.decoder import Decoder
from builder.Text_Image.encoder_bimodal import Encoder_B
from builder.Text_Image.decoder_bimodal import Decoder_B

def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True


def count_parameters(model):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: 
            continue
        param = parameter.numel()
        table.add_row([name, param])
        total_params += param
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params


class MineCraft(Dataset):
    '''
    Main Dataset that prepares data for training
    '''
    def __init__(self, data_items):
        self.inputs = []
        for i, data in enumerate(tqdm(data_items)):
            dialog,encoder_inputs, decoder_inputs, decoder_outputs, grid_repr_inputs, action_repr_inputs, location_mask, raw_input = data
            """
            encoder_inputs: [max_length]
            grid_repr_inputs: [act_len, 8, 11, 9, 11]
            action_repr_inputs: [act_len, 11]
            location_mask: [act_len, 1089]
            labels: [act_len, 7]
            """               
            self.inputs.append((
                dialog,
                encoder_inputs,  # [100]
                decoder_inputs, 
                decoder_outputs,
                grid_repr_inputs, # [8, 11, 9, 11]
                action_repr_inputs, # [7]
                location_mask
            ))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]


def main(args, config):
    saved_model = args.saved_models_path
    if not os.path.exists(saved_model):
        os.mkdir(saved_model)
    writer = SummaryWriter(log_dir=saved_model)
    f_output = open(os.path.join(saved_model, 'output.txt'), 'w')

    train_config = config["train_config"]
    batch_size = config["train_config"]["batch_size"]
    print("\nHyperparameter configuration written to {}.\n".format(os.path.join(saved_model, 'config.json')))

    with open(args.encoder_vocab_path, 'rb') as f:
        encoder_vocab = pickle.load(f)
        
    with open(args.decoder_vocab_path, 'rb') as f:
        decoder_vocab = pickle.load(f)
    
    #loads the train dataset
    traindataset = BuilderDataset(args, split='train', encoder_vocab=None,  decoder_vocab=None)
    train_items = traindataset.items
    train_dataset = MineCraft(train_items)
    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    print('Finish training data set loading.\n')
    
    #loads the valid dataset
    valdataset = BuilderDataset(args, split='val', encoder_vocab=None,  decoder_vocab=None)
    valid_items = valdataset.items
    valid_dataset = MineCraft(valid_items)
    valid_dataloader = DataLoader(valid_dataset, batch_size=1, shuffle=True)
    print('Finish validation data set loading.\n')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using {}'.format(device))
    
    #different enoders defined given the modality usage
    if args.modality == "text":
        encoder = Encoder(encoder_vocab, config).to(device)
        decoder = Decoder(decoder_vocab, config).to(device)
        
    else:
        encoder = Encoder_B(encoder_vocab, config).to(device)
        decoder = Decoder_B(decoder_vocab, config).to(device)
    
    #load the prev trained models
    if args.from_trained:
        encoder.load_state_dict(torch.load(os.path.join(saved_model, "encoder.pt")))
        decoder.load_state_dict(torch.load(os.path.join(saved_model, "decoder.pt")))


    with open(os.path.join(saved_model, 'config.json'), 'w') as f:
        json.dump(config, f)

    optimizer_encoder = optim.Adam(encoder.parameters(), lr=train_config["lr"], betas=(train_config["beta1"], train_config["beta2"]))
    optimizer_decoder = optim.Adam(decoder.parameters(), lr=train_config["lr"], betas=(train_config["beta1"], train_config["beta2"]))
    criterion = nn.CrossEntropyLoss()
    
    training_loss = []
    validation_loss = []

    for epoch in range(train_config['num_epochs']):
        print("Training...")
        encoder.train()
        decoder.train()
        
        total_loss = 0.0
        total_tokens = 0.0
        
        for i, data in enumerate(tqdm(train_dataloader)): 
            dialog, encoder_inputs, decoder_inputs, decoder_outputs, grid_repr_inputs, action_repr_inputs, location_mask = data
            """
            encoder_inputs: [batch_size, max_length]
            grid_repr_inputs: [batch_size, 8, 11, 9, 11]
            action_repr_inputs: [batch_size, 11]
            labels: [batch_size, 7]
            location_mask: [batch_size, 1089]
            """
            if args.modality == "text":
                encoded_outs, encoder_context, cnxt = encoder(dialog, encoder_inputs.long().to(device), grid_repr_inputs.squeeze(0).to(device), action_repr_inputs.squeeze(0).to(device), location_mask.squeeze(0).to(device))
                # encoder_context_: last hidden state that has be used with decoder inputs
                # last_hidden : last_hidden state of the lstm that has be loaded for the decoder
                encoder_context_ = cnxt[-1]
                last_hidden = tuple(h.to(device) for h in encoder_context)

                loss = 0.0
                for l in range(len(decoder_inputs[0])):
                    decoder_input = decoder_inputs[0][l].view(1, -1)
                    out = decoder(decoder_input.long().to(device), encoder_context_.to(device), last_hidden)
                    loss += criterion(out, decoder_outputs[0][l].view(1).long().to(device))


                norm_loss = loss/float(len(decoder_inputs[0]))
                optimizer_encoder.zero_grad()
                optimizer_decoder.zero_grad()
                norm_loss.backward()
                total_tokens += len(decoder_inputs[0])
                optimizer_encoder.step()
                optimizer_decoder.step()
                total_loss += loss.item()
                
            else:
                encoded_outs, encoder_context, cnxt, weights = encoder(dialog,encoder_inputs.long().to(device), grid_repr_inputs.squeeze(0).to(device), action_repr_inputs.squeeze(0).to(device), location_mask.squeeze(0).to(device))

                encoder_context_ = cnxt[-1]
                last_hidden = tuple(h.to(device) for h in encoder_context)

                loss = 0.0
                for l in range(len(decoder_inputs[0])):
                    decoder_input = decoder_inputs[0][l].view(1, -1)
                    out = decoder(decoder_input.long().to(device), encoder_context_.to(device), last_hidden, weights.to(device))
                    loss += criterion(out, decoder_outputs[0][l].view(1).long().to(device))


                norm_loss = loss/float(len(decoder_inputs[0]))
                optimizer_encoder.zero_grad()
                optimizer_decoder.zero_grad()
                norm_loss.backward()
                total_tokens += len(decoder_inputs[0])
                optimizer_encoder.step()
                optimizer_decoder.step()
                total_loss += loss.item()
            
            
        train_loss = total_loss/total_tokens
        print('Train | Loss: ',train_loss)
        training_loss.append(train_loss)


        encoder.eval()
        decoder.eval()
        total_val_loss = 0.0
        total_val_tokens = 0.0
        
        with torch.no_grad():

            for i, data in enumerate(tqdm(valid_dataloader)):
                #best_val_loss = None
                dialog, encoder_inputs, decoder_inputs, decoder_outputs, grid_repr_inputs, action_repr_inputs, location_mask = data
                
                if args.modality == "text":
                    encoded_outs, encoder_context, cnxt = encoder(dialog, encoder_inputs.long().to(device), grid_repr_inputs.squeeze(0).to(device), action_repr_inputs.squeeze(0).to(device), location_mask.squeeze(0).to(device))

                    encoder_context_ = cnxt[-1]
                    last_hidden = tuple(h.to(device) for h in encoder_context)

                    v_loss = 0.0
                    for l in range(len(decoder_inputs[0])):
                        decoder_input = decoder_inputs[0][l].view(1, -1)
                        out = decoder(decoder_input.long().to(device), encoder_context_.to(device), last_hidden)
                        v_loss += criterion(out, decoder_outputs[0][l].view(1).long().to(device))


                    norm_loss = v_loss/float(len(decoder_inputs[0]))
                    total_val_tokens += len(decoder_inputs[0])
                    total_val_loss += loss.item()
                else:
                    encoded_outs, encoder_context, cnxt, weights = encoder(dialog, encoder_inputs.long().to(device), grid_repr_inputs.squeeze(0).to(device), action_repr_inputs.squeeze(0).to(device), location_mask.squeeze(0).to(device))

                    encoder_context_ = cnxt[-1]
                    last_hidden = tuple(h.to(device) for h in encoder_context)

                    v_loss = 0.0
                    for l in range(len(decoder_inputs[0])):
                        decoder_input = decoder_inputs[0][l].view(1, -1)
                        out = decoder(decoder_input.long().to(device), encoder_context_.to(device), last_hidden, weights.to(device))
                        v_loss += criterion(out, decoder_outputs[0][l].view(1).long().to(device))

                    norm_loss = v_loss/float(len(decoder_inputs[0]))
                    total_val_tokens += len(decoder_inputs[0])
                    total_val_loss += loss.item()


            valid_loss = total_val_loss/total_val_tokens
            print('Valid | Loss: ',valid_loss)
            validation_loss.append(valid_loss)

            #if not best_val_loss or total_val_loss <= best_val_loss:
    print("Saving Encoder at {}".format(os.path.join(saved_model, "encoder.pt")))
    torch.save(encoder.state_dict(), os.path.join(saved_model, "encoder.pt"))
    print("Saving Decoder at {}".format(os.path.join(saved_model, "decoder.pt")))
    torch.save(decoder.state_dict(), os.path.join(saved_model, "decoder.pt"))
    best_val_loss = total_val_loss
                
    epoch = list(range(1,train_config['num_epochs']+1))
    display_plots(epoch, training_loss, validation_loss, "loss", args.modality)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--config_path', type=str, default='./builder/config.json')
    parser.add_argument('--saved_models_path', type=str, default='./default_path', help='path for saving trained models')
    parser.add_argument('--encoder_vocab_path', type=str, default='../data/vocabulary/glove.42B.300d-lower-1r-speaker-oov_as_unk-all_splits/vocab.pkl')
    parser.add_argument('--decoder_vocab_path', type=str, default='../data/vocabulary/glove.42B.300d-lower-1r-speaker-oov_as_unk-all_splits-builder_only/vocab.pkl', help='path for encoder vocabulary wrapper')
    # Args for dataset
    parser.add_argument('--json_data_dir', type=str, default="builder_data_with_glove") 
    parser.add_argument('--load_items', default=True, action='store_false')
    parser.add_argument('--from_trained', default='')
    parser.add_argument('--modality', type=str, default="text") 

    args = parser.parse_args()
    with open(args.config_path, "r") as fp:
        config = json.load(fp)
    config['train_config']['lr'] = args.lr
    config['train_config']['json_data_dir'] = args.json_data_dir
    config['seed'] = args.seed
    seed_torch(args.seed)
    main(args, config)

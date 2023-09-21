# Learning to Ask Task

## 1. Preprocess
These are the steps for the train,test and validation set generation. 
```
cd builder
python3 data_loader.py --split train
python3 data_loader.py --split val
python3 data_loader.py --split test
python3 dataloader.py --split train --json_data_dir ../builder_with_questions_data
python3 dataloader.py --split val --json_data_dir ../builder_with_questions_data
python3 dataloader.py --split test --json_data_dir ../builder_with_questions_data
cd ..
```

The `data_loader.py` generates *\<split\>-samples.pkl* which contains samples of the ground truth builder action sequences.
It also generates *\<split\>-json.pkl* which contains the game log / dialog history between Architect and Builder.

Now, the `dataloader.py` generates the actual dataloader dataset where each instance contains Utterance, Grid representaion, Action representation, labels(which are later changed (during training) to 'execute, clarification or others' in case to learn_to_ask task, 'execute, clarification, post_conv_ack or others' in case to learn_to_ask_and_acknowledge task) and location masks. 

## 2.Train

[train.py](./train.py): Trains both encoder and decoder for both task. Incase of learn to ask task, it saves the model at *model.pt* file while for the learn_to_ask_and_acknowledge task, it saves the encoder and decoder networks separately in *encoder.pt* and *decoder.pt* respectively.

`--json_data_dir` :This argument has to be passed as it provides the train function with input data which is stored in builder_with_questions_data. So, builder_with_questions_data directory has be passed using this argument.

`--task_name` : This argument is used to define the task, so we can either pass learn_to_ask or learn_to_ask_and_acknowledge through this.

`--modality` : Here we define if the model is going to be trained using only the data on singular "Text" modality or it should be trained on "Text+Image". If its just text, we need to pass "unimodal" else we have to pass "multimodal".

`--attn` : The attention model that has be used has to be passed here. The original paper uses cross attention layer, so we have that option of "original", else we can also use "GSA" which uses gated self attention along with unified attention(modal fusion) for the decoder network. This GSA network is taken from this [paper](https://arxiv.org/pdf/1908.04107.pdf).

`--saved_models_path` : This argument is used if you want to start with a pre-tarined model which is stored in the directory model_path. So, "model_path" has to be given as parameter here. If this argument remains blank, the code create another directory called "default_path" and stores the new model there.

A sample train,py call is given below.

```
python3 train.py --json_data_dir builder_with_questions_data --task_name learn_to_ask --saved_models_path model_path --modality unimodal --attn original
```
or
```
python3 train.py --json_data_dir builder_with_questions_data --task_name learn_to_ask_and_acknowledge --saved_models_path model_path --modality multimodal --attn GSA
```

At the end of the train.py, we also create a directory called "model_plot" which contains the loss_vs_epoch and acc_vs_epoch plots for both training and validation phase. 


## 3, Test

[test.py](./test.py) functions the same way as the train. The same arguments are to be passed. The metrics used for evaluations are **Accuracy**. A sample of how to call the train function can be seen below.

```
python3 test.py --json_data_dir builder_with_questions_data --task_name learn_to_ask --saved_models_path model_path --modality unimodal --attn original
```
or
```
python3 test.py --json_data_dir builder_with_questions_data --task_name learn_to_ask_and_acknowledge --saved_models_path model_path --modality multimodal --attn GSA

``` 
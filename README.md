# Project: Learning to Ask Clarification Questions and Generation of Builder Utterances in Minecraft
This is the final project for the reproduction of "[**Learning to Execute Actions or Ask Clarification Questions**](https://aclanthology.org/2022.findings-naacl.158/)". This project concerns the Builder--an intelligent agent which executes an instructor's (the Architect) command--in the popular MineCraft dataset and how it learns to ask clarification questions if the instructions from the Architect are not clear. An example of the following scene can be found in the introduction part of "[**Original Repo**](https://github.com/ZhengxiangShi/LearnToAsk)" of this experiment or [here](./Asset/example.png).

After successful reproduction of the project, we have also made several changes to the data set and the original problem statement of the Learning to Ask task. We have introduced Sentence-Transformer-based encoders which encode the conversation, added a Unified Attention layer to the decoder for multimodal fusion, and we have also experimented with a model that works to generate Next Builder Utterances based on a Encoder-Decoder Model.

Overall, we  have worked on three problems:
1. **Learn to Ask**
2. **Learn to Ask and Acknowledge**
3. **Builder Utterance Generation**

The contributors: Saswat Dash, Pace Bailey, Özgecan Yuzer

## Dependencies
The dependecies of the above paper, that we used for used for reproduction project, are given below. 
```
python==3.7
torch==1.7
tensorboardX
prettytable
```
If you want to run the code in our base, you can run the following command to install all dependencies.
```
pip install -r requirements.txt
```

For the training to be faster, we recommend using a GPU. For our experiments, we used the following GPU: NVIDIA GeForce GTX 1080 Ti with CUDA 11.6. We have uploaded a script to check the name of your GPU and cuda version in [version.ipynb](version.ipynb).

## Code and Dataset

- The raw dataset `Minecraft Dialogue Corpus` is from the [repository](https://github.com/prashant-jayan21/minecraft-bap-models#raw-data).
- `builder_utterance_labels.json`: Annotations of all builder utterances. Please ignore `builder_utterance_labels.txt`, which is our draft version.
### 1. Dataset Download

Please download the [original dataset](https://drive.google.com/file/d/1jAu_LymRSlqNJznViJZoi7xf8O9V6pUo/view?usp=sharing).

### 2. Our Experiments And Where To Find Them
**Learn to Ask**

This is the original task where make the Builder learns to ask clarification questions. It is trained based on a Utterance Encoder and Action Decoder. This is basically a classification problem, where we check if the predicted action type logits (decoder output) are of the class execute, clarification, or others.

The _execute_ class suggests the Builder decided to excute the command based on Architect's information. We do not predict the next action sequence which was done in the Joint Learning Task as well as Collborative Building Task in the original paper. 

The _clarification_ class suggests that the Builder is asking for clarification instead of executing the action. The Builder utterance data can be found in `builder_utterance_labels.json`. The data is divided into 8 categories, which are described in the original paper. The authors have used *Instruction Level Questions* and *Task Level Questions* for these categories and all the other 6 kinds are seprated into the category of *Others*. While investigating the 6 types, it was observed that there is a category called *Verification Questions* whose examples include "Is this the cross you wanted?". Now, this is clearly a clarification question. So, we decided to included that as well in _clarification_ category as well, which helped us correct the data and was useful for creating more examples for _clarification_ class.

The code for this experiment is given in LearnToAsk directory and details about the training procedure can be found [here](./LearnToAsk/README.md).

**Learn to Ask and Acknowledge**

This experiment follows the previous experiment, but here we have introduced another class called "Post Conversation Acknowledment". This includes the categories of *Suggestions*, *Display Understanding*, and *Status Update*. This class creation is very important as it helps us check if the Builder is giving any feedback to the Architect about their instruction or if they are just making small talk.

The code for this experiment can also be found in LearnToAsk directory and details about the training procedure can be found [here](./LearnToAsk/README.md).

**Builder Utterance Generation**

Very similar to the task described [here](https://aclanthology.org/P19-1537.pdf) which talks about the Architect Utterance Generation Rask, we have decided to go with the Builder Utterance Generation Task. This task helps the Builder learn when to ask correct clarification questions and become more intelligent about the information it needs from the Architect. 

To solve this problem, we have adopted a encoder-decoder based moddel. The encoder encodes both the Dialgue History and World State using GloVE+BiLSTM and 3D-CNN model. The hidden state generated from the encoder is used to initialize the Decoder LSTM+Unified-Attention network. The structure of these models is very similar to the paper cited above. 

The code for this experiment can also be found in Builder_utterance_gen directory and details about the training procedure can be found [here](./Builder_utterance_gen/README.md).


### 3. Vocab Creation
`Learn To Ask` or `Learn to ask and acknowledge`: If this has to be trained using GloVe embeddings, we need to download the embeddings using the following steps given below. These use the whole of dialogue history to create the vocabulary.

```
unzip data.zip
cd data
wget https://nlp.stanford.edu/data/glove.42B.300d.zip
unzip glove.42B.300d.zip
cd ../LearnToAsk/builder
python3 vocab.py --lower --use_speaker_tokens --oov_as_unk --all_splits --add_builder_utterances
cd ../..
```
**Note** Only use this when you wanna use GloVe embeddings to encode the dialogue history.

`Builder Utterance Generation`: We only use Glove Embeddings for the Utterance encoding. But for this case, we do not create the vocabulary using all the dialogues, instead we use only the builder utterance. Those can be obtained using the steps below.
```
unzip data.zip
cd data
wget https://nlp.stanford.edu/data/glove.42B.300d.zip
unzip glove.42B.300d.zip
cd ../Builder_utterance_gen/builder
python3 vocab.py --lower --use_speaker_tokens --oov_as_unk --all_splits --add_builder_utterances
python3 vocab.py --lower --use_speaker_tokens --oov_as_unk --all_splits --builder_utterances_only
cd ../..
```

The first vocab file call generates the vocabulary for encoder and the second one generates the vocabulary for the decoder.

The details of the vocab parameters and arguments are given [here](https://github.com/prashant-jayan21/minecraft-bap-models/blob/master/docs/vocab.md).


## References for the code implemented

Original work for Learn To Ask:

[1] https://github.com/ZhengxiangShi/LearnToAsk 

Architect Utterance Generation Repo:

[2] https://github.com/prashant-jayan21/minecraft-dialogue-models/



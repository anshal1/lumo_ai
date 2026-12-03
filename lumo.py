# training data - https://huggingface.co/datasets/roneneldan/TinyStories/tree/main

import json
import os
import re

import torch
import torch.nn.functional as F

BLOCK_SIZE = 12
pattern = r"""<\|endoftext\|>| ?[a-zA-Z]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""
stoi_path = "./vocab/stoi.json"
itos_path = "./vocab/itos.json"
words = []

def split_sentence(sentence: str):
   word_token = re.findall(pattern, sentence)
   print(word_token)
   return word_token


def read_train_file():
    if os.path.exists(stoi_path) and os.path.exists(itos_path) and os.path.exists("./model.pth"):
        return
    print("Reading Training File")
    # iter = 0
    with open("./data/sample.txt") as f:
        while True:
            chunk = f.readline()
            chunk = chunk.lower()
            if chunk == "":
                break
            word_token = re.findall(pattern, chunk)
            # print(word_token)
            words.extend(word_token)
            # iter+=1
            # if iter > 5:
            #     sys.exit(0)
    print("Finished reading the file")

read_train_file()
if os.path.exists(stoi_path) and os.path.exists(itos_path):
    with open(stoi_path, "r", encoding="utf-8") as f:
        stoi = json.load(f)
        with open(itos_path, "r", encoding="utf-8") as f:
            itos = json.load(f)
else:
    vocab_words = list(set(words))
    print("Creating Vocab")
    stoi = {s:i+2 for i,s in enumerate(vocab_words)}
    stoi["<start>"] = 0
    stoi["<unk>"] = 1
    itos = {str(i):s for s,i in stoi.items()}
    # convert the words list into a list of token id

    with open(stoi_path, "w", encoding="utf-8") as f:
        json.dump(stoi, f, indent=4, ensure_ascii=False)
        with open(itos_path, 'w', encoding="utf-8") as f:
            json.dump(itos, f, indent=4, ensure_ascii=False)


words = [stoi.get(word, stoi["<unk>"]) for word in words]
end_of_text_idx = stoi["<|endoftext|>"]

# not ideal for large data set
# def create_data_set(word_list: list[str], block_size: int)-> tuple[list[list[int]], list[int]]:
#     print("Creating Dataset")
#     input: list[list[int]] = []
#     output: list[int] = []
#     # padding with start
#     context = [0] * block_size
#     for word in word_list:
#
#         ix = stoi[word]
#         input.append(context)
#         # start = ""
#         # for i in context:
#         #     start += itos[i]
#         # print(f"For {start} ---> {word}")
#         output.append(ix)
#         context = context[1:] + [ix]
#
#     return input, output

# if os.path.exists("./input_output.pt"):
#     checkpoint = torch.load("./input_output.pt")
#     X,Y = torch.tensor(checkpoint["X"]), torch.tensor(checkpoint["Y"])
# else:
#     print("Creating Vocab")
#     X,Y = create_data_set(words, BLOCK_SIZE)
#     torch.save({"X": X, "Y": Y}, "./input_output.pt")
#     X = torch.tensor(X)
#     Y = torch.tensor(Y)
#     print(X.shape)
#     print(Y.shape)

def create_batch_dataset(tokens: list[int], no_of_batch: int, block_size: int) :
    input = []
    output = []

    tokens_len = len(tokens)
    for _ in range(no_of_batch):
        ix = torch.randint(0, tokens_len - block_size, (1,)).item()
        ix = int(ix)
        context = tokens[ix:ix+block_size]
        outp = tokens[ix + block_size]
        input.append(context)
        output.append(outp)
    return torch.tensor(input), torch.tensor(output)


vocab_size = len(stoi)
initial_loss = torch.tensor(vocab_size/1).float().log()
print(initial_loss)
# -11.1300
# sys.exit(0)
g = torch.Generator().manual_seed(20004)
no_of_vec_dim_for_word = 64
hidden_layer_neuron = no_of_vec_dim_for_word * 8
hidden_layer_2_neuron = hidden_layer_neuron * 2
if os.path.exists("./model.pth"):
    checkpoint = torch.load("./model.pth")
    embed_vector = checkpoint["emb"]
    hidden_layer = checkpoint["hidden"]
    bias = checkpoint["bias"]
    weight = checkpoint["weight"]
    weight_bias = checkpoint["weigth_bias"]
    hidden_layer2 = checkpoint["hidden_2"]
    hidden_layer_2_bias = checkpoint["hidden_2_bias"]
else:
    embed_vector = torch.randn((vocab_size, no_of_vec_dim_for_word), generator=g)
    # print(embed_vector.shape)


    hidden_layer = torch.randn(((no_of_vec_dim_for_word * BLOCK_SIZE), hidden_layer_neuron), generator=g) * 5/3  / ((no_of_vec_dim_for_word * BLOCK_SIZE) ** 0.5)
    bias = torch.randn(hidden_layer_neuron, generator=g) * 0.01
    # print(hidden_layer.shape)
    hidden_layer2 = torch.rand((hidden_layer_neuron, hidden_layer_2_neuron), generator=g) * 5/3  / (hidden_layer_neuron ** 0.5)
    hidden_layer_2_bias = torch.randn(hidden_layer_2_neuron) * 0.01

    weight = torch.randn((hidden_layer_2_neuron, vocab_size), generator=g) * 0.001
    weight_bias = torch.randn(vocab_size, generator=g) * 0.01


    parameters = [embed_vector, hidden_layer, bias, weight, weight_bias]

    for p in parameters:
        p.requires_grad = True


    iter = 50000
    mini_batch_size = 100
    for i in range(iter):
        if i % 1000 == 0:
            print(f"Step: {i}")
        X,Y = create_batch_dataset(tokens=words, block_size=BLOCK_SIZE, no_of_batch=mini_batch_size)
        emb = embed_vector[X]
        h = torch.tanh(emb.view(-1, no_of_vec_dim_for_word * BLOCK_SIZE)) @ hidden_layer + bias
        h = torch.tanh(h @ hidden_layer2 + hidden_layer_2_bias)
        logits = h @ weight + weight_bias
        loss = F.cross_entropy(logits, Y)

        for p in parameters:
            p.grad = None
        loss.backward()

        rate = 0.01
        with torch.no_grad():
            for p in parameters:
                if p.grad is not None:
                    p -= rate * p.grad
        if i % 50 == 0:
            print(loss.item())


    torch.save({
        "emb": embed_vector,
        "hidden": hidden_layer,
        "bias": bias,
        "weight": weight,
        "weigth_bias": weight_bias,
        "hidden_2": hidden_layer2,
        "hidden_2_bias": hidden_layer_2_bias
    }, "model.pth")

# temporary solution to print the out nicely

def detokenize(tokens):
    text = " ".join(tokens)

    # Remove spaces before punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)

    # Remove spaces after opening brackets
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)

    # Remove spaces before closing brackets
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)

    # Fix spaces around apostrophes
    text = re.sub(r"\s+'\s*", "'", text)

    return text.strip()
for i in range(1):
    print("Generating word")
    out = []
    input = [0] * BLOCK_SIZE
    while True:
        emb = embed_vector[torch.tensor(input)]
        h = torch.tanh(emb.view(-1, (no_of_vec_dim_for_word * BLOCK_SIZE))) @ hidden_layer + bias
        h = torch.tanh(h @ hidden_layer2 + hidden_layer_2_bias)
        logits = h @ weight + weight_bias
        prob = torch.softmax(logits, dim=-1)
        ix = torch.multinomial(prob, num_samples=1).item()
        input = input[1:] + [ix]
        if ix == end_of_text_idx:
            print(detokenize(out))
            break
        out.append(itos[str(ix)])

## My learning journey so far - [Here](https://github.com/anshal1/llm-from-scratch)

# Lumo v0.2

**Latest Version Branch: v0.2**

**A small language model built from scratch using PyTorch.**

Lumo is an experimental neural language model designed to explore the fundamentals of language modeling. Instead of relying on a pretrained model or an external LLM API, Lumo learns patterns from text data and generates text one token at a time.

The project is primarily a learning exercise focused on understanding how language models work under the hood.

## Features

- Custom regex-based tokenizer
- Vocabulary creation with token-to-index (`stoi`) and index-to-token (`itos`) mappings
- Trainable token embeddings
- Context-based next-token prediction
- Neural network with a hidden layer and `tanh` activation
- Training using cross-entropy loss and backpropagation
- Text generation using probability distributions and sampling
- Model parameter serialization using PyTorch

## Architecture

Lumo v0.1 uses a simple feed-forward neural network language model.

```text
Input Context
     |
     v
Token IDs
     |
     v
Embedding Layer
     |
     v
Flattened Embeddings
     |
     v
Hidden Layer (tanh)
     |
     v
Output Layer
     |
     v
Logits
     |
     v
Softmax + Sampling
     |
     v
Next Token
```

The model takes a fixed-size context of previous tokens, converts them into embeddings, and predicts a probability distribution over the vocabulary for the next token.

During generation, the predicted token is appended to the context, and the process repeats until an end-of-text token is generated.

## Technology Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Data Processing:** Regular Expressions
- **Training Data:** TinyStories dataset - https://huggingface.co/datasets/roneneldan/TinyStories/tree/main

## Training

Lumo is trained using next-token prediction.

For every training example:

1. A fixed-size context is sampled from the tokenized text.
2. The context is converted into embedding vectors.
3. The embeddings pass through a hidden layer with `tanh` activation.
4. The output layer produces logits for every vocabulary token.
5. Cross-entropy loss measures the prediction error.
6. Backpropagation calculates gradients.
7. Gradient descent updates the model parameters.

## Text Generation

Lumo generates text autoregressively:

1. Start with an initial context.
2. Calculate the next-token probabilities.
3. Sample a token from the probability distribution.
4. Append the token to the context.
5. Repeat until the end-of-text token is generated.

Generated tokens are then converted back into readable text.

## Project Structure

```text
lumo/
├── data/
│   └── training data
├── vocab/
│   ├── stoi.json
│   └── itos.json
├── model.pth - trained parameters
├── main.py
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- PyTorch
- Git

### Installation

Clone the repository:

```bash
git clone <repository-url>
cd lumo
```

Install PyTorch in your Python environment:

```bash
pip install torch
```

Place your training text file at:

```text
data/sample.txt
```

Run the training and generation script:

```bash
python lumo.py
```

## Current Limitations

Lumo v0.1 is an early experimental model and has several limitations:

- Uses a simple feed-forward architecture rather than a Transformer.
- Has a fixed context window.
- Uses a basic regex-based tokenizer.
- Has limited language understanding and generation capabilities.
- Generation quality depends heavily on the training data and vocabulary.
- Does not support instruction following or conversational interactions.

## Roadmap

- [ ] Improve tokenization and text detokenization
- [ ] Improve training data preprocessing
- [ ] Add validation loss tracking
- [ ] Implement temperature-based sampling
- [ ] Experiment with different context window sizes
- [ ] Add checkpointing and training resumption
- [ ] Explore deeper neural network architectures
- [ ] Experiment with self-attention and Transformer architecture

## Motivation

The goal of Lumo is to understand the internal mechanics of language models by implementing the essential components myself, from tokenization and embeddings to training and autoregressive text generation.

This project is an ongoing exploration of machine learning and neural network fundamentals.

Thank you for checkout my LLM journey

# training data - https://huggingface.co/datasets/roneneldan/TinyStories/tree/main

import json
import os
import re
from collections import Counter
import string

stoi_path = "./vocab/stoi.json"
itos_path = "./vocab/itos.json"
pattern = r'\w+|[^\w\s]'
if os.path.exists(stoi_path) and os.path.exists(itos_path):
    with open(stoi_path, "r", encoding="utf-8") as f:
        stoi = json.load(f)
        with open(itos_path, "r", encoding="utf-8") as f:
            itos = json.load(f)
else:
    words = Counter()

    with open("./data/train.txt") as f:
        for line in f:
            wrd = re.findall(pattern, line.lower().replace("<|endoftext|>", ""))
            words.update(wrd)

    stoi = {s:i+2 for i,s in enumerate(words)}
    stoi["<|endoftext|>"] = 0
    stoi["<start>"] = 1
    itos = {i:s for s,i in stoi.items()}

    with open(stoi_path, "w", encoding="utf-8") as f:
        json.dump(stoi, f, indent=4, ensure_ascii=False)
        with open(itos_path, 'w', encoding="utf-8") as f:
            json.dump(itos, f, indent=4, ensure_ascii=False)


print(stoi)

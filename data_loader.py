import os
import urllib.request
import torch
from collections import Counter

class TextDataset(torch.utils.data.Dataset):
    def __init__(self, data, context_len, vocab):
        self.data = data
        self.context_len = context_len
        self.vocab = vocab
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for i, ch in enumerate(vocab)}

    def __len__(self):
        return len(self.data) - self.context_len

    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.context_len + 1]
        encoded = [self.stoi.get(c, self.stoi.get('<unk>', 0)) for c in chunk]
        x = torch.tensor(encoded[:-1], dtype=torch.long)
        y = torch.tensor(encoded[1:], dtype=torch.long)
        return x, y

def get_tokenizer(text, level='char'):
    if level == 'char':
        vocab = sorted(list(set(text)))
        return vocab, text
    elif level == 'word':
        tokens = text.split()
        counter = Counter(tokens)
        vocab = sorted(counter.keys())
        vocab.append('<unk>')
        return vocab, tokens

def load_data(dataset_name, level='char', cache_dir='data'):
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    
    file_path = os.path.join(cache_dir, f'{dataset_name}.txt')
    
    urls = {
        'tiny_shakespeare': 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
        'wikitext2': 'https://raw.githubusercontent.com/pytorch/examples/master/word_language_model/data/wikitext-2/train.txt',
        'ptb': 'https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.train.txt'
    }

    if not os.path.exists(file_path):
        print(f"Downloading {dataset_name}")
        try:
            urllib.request.urlretrieve(urls[dataset_name], file_path)
        except Exception as e:
            print(f"Error downloading {dataset_name}.")
            return None, None

    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    vocab, tokens = get_tokenizer(text, level)
    return vocab, tokens
import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearModel(nn.Module):
    def __init__(self, vocab_size, context_len, embed_dim=64):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.linear = nn.Linear(context_len * embed_dim, vocab_size)
        self.context_len = context_len

    def forward(self, x):
        B, T = x.size()
        x = self.token_embedding(x) 
        x = x.view(B, -1) 
        logits = self.linear(x) 
        return logits

class MLPModel(nn.Module):
    def __init__(self, vocab_size, context_len, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.context_len = context_len
        self.net = nn.Sequential(
            nn.Linear(context_len * embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, x):
        B, T = x.size()
        x = self.token_embedding(x).view(B, -1)
        logits = self.net(x)
        return logits

class AttentionModel(nn.Module):
    def __init__(self, vocab_size, context_len, embed_dim=64, num_heads=4):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(context_len, embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)
        self.context_len = context_len

    def forward(self, x):
        B, T = x.size()
        pos = torch.arange(0, T, dtype=torch.long, device=x.device)
        x = self.token_embedding(x) + self.pos_embedding(pos)
        
        mask = torch.triu(torch.ones(T, T) * float('-inf'), diagonal=1).to(x.device)
        
        attn_out, _ = self.mha(x, x, x, attn_mask=mask, is_causal=True)
        x = self.ln(x + attn_out)
        
        logits = self.head(x[:, -1, :]) 
        return logits

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, context_len, embed_dim=64, num_heads=4, num_layers=2, tie_weights=False):
        super().__init__()
        self.context_len = context_len 
        
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(context_len, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(embed_dim, vocab_size)
        if tie_weights:
            self.head.weight = self.token_embedding.weight

    def forward(self, x):
        B, T = x.size()
        if T > self.context_len:
             x = x[:, -self.context_len:]
             T = self.context_len

        pos = torch.arange(0, T, dtype=torch.long, device=x.device)
        x = self.token_embedding(x) + self.pos_embedding(pos)
        
        mask = torch.triu(torch.ones(T, T) * float('-inf'), diagonal=1).to(x.device)
        
        x = self.transformer(x, mask=mask, is_causal=True)
        logits = self.head(x[:, -1, :])
        return logits
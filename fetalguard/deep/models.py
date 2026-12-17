"""Deep models for 1 Hz CTG traces, input (batch, channels, 1800).

CNN1D        5 conv blocks (conv-BN-ReLU-maxpool), global average + max pooling, linear head.
CNNLSTM      3 conv blocks (x8 down-sampling, 225 steps) then a bidirectional LSTM, mean + last pooling.
Transformer  30-s patch embedding (60 tokens) + learned positions, 4 encoder layers, mean pooling.
MultimodalCNN after Petrozziello et al. 2019: one conv branch per input (FHR, UC, signal quality),
             features concatenated before the head, so each modality gets its own filters.
All return one logit (binary tasks).
"""
from __future__ import annotations

import torch
from torch import nn


def block(cin, cout, k=7, pool=2, drop=0.1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(),
                         nn.MaxPool1d(pool), nn.Dropout(drop))


class CNN1D(nn.Module):
    def __init__(self, cin=2, width=32, drop=0.3):
        super().__init__()
        ch = [cin, width, width, 2 * width, 2 * width, 4 * width]
        self.body = nn.Sequential(*[block(ch[i], ch[i + 1]) for i in range(5)])
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * ch[-1], 1))

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(1)


class CNNLSTM(nn.Module):
    def __init__(self, cin=2, width=32, hidden=64, drop=0.3):
        super().__init__()
        self.conv = nn.Sequential(block(cin, width), block(width, 2 * width), block(2 * width, 2 * width))
        self.lstm = nn.LSTM(2 * width, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * hidden, 1))

    def forward(self, x):
        h = self.conv(x).transpose(1, 2)
        o, _ = self.lstm(h)
        return self.head(torch.cat([o.mean(1), o[:, -1]], 1)).squeeze(1)


class Transformer(nn.Module):
    def __init__(self, cin=2, d=64, layers=4, heads=4, patch=30, length=1800, drop=0.2):
        super().__init__()
        self.embed = nn.Conv1d(cin, d, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, length // patch, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 1))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        h = self.embed(x).transpose(1, 2) + self.pos
        return self.head(self.enc(h).mean(1)).squeeze(1)


class MultimodalCNN(nn.Module):
    def __init__(self, width=24, drop=0.3):
        super().__init__()
        def branch():
            ch = [1, width, width, 2 * width, 2 * width]
            return nn.Sequential(*[block(ch[i], ch[i + 1]) for i in range(4)])
        self.fhr, self.uc, self.q = branch(), branch(), branch()
        self.head = nn.Sequential(nn.Linear(3 * 2 * 2 * width, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, x):
        feats = []
        for i, br in enumerate((self.fhr, self.uc, self.q)):
            h = br(x[:, i:i + 1])
            feats.append(torch.cat([h.mean(-1), h.amax(-1)], 1))
        return self.head(torch.cat(feats, 1)).squeeze(1)


MODELS = {"CNN1D": (CNN1D, 2), "CNN-LSTM": (CNNLSTM, 2), "Transformer": (Transformer, 2), "MultimodalCNN": (MultimodalCNN, 3)}


def make(name):
    cls, cin = MODELS[name]
    return (cls() if name == "MultimodalCNN" else cls(cin=cin)), cin

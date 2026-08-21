import torch
from torch import nn


class MultiHeadedAttention(nn.Module):
    """
    Implements the Multiheaded attention layer as a class. Can be called as
    `from layers.MultiHeadedAttention import MultiHeadedAttention`

    Please look at the notebook (multi-headed)[Topics/MultiHeadedAttention.ipynb] for further details
    and implementation logic    .
    """
    def __init__(self, h, d_model):
        super(MultiHeadedAttention, self).__init__()

        self.d_model = d_model
        self.heads = h
        self.d_k = d_model // h

        self.W_q = torch.nn.Parameter(torch.randn(d_model, d_model) * torch.sqrt(2.0 / d_model))
        self.W_k = torch.nn.Parameter(torch.randn(d_model, d_model) * torch.sqrt(2.0 / d_model))
        self.W_v = torch.nn.Parameter(torch.randn(d_model, d_model) * torch.sqrt(2.0 / d_model))
        self.W_o = torch.nn.Parameter(torch.randn(d_model, d_model) * torch.sqrt(2.0 / d_model))

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        Q = Q.view(batch_size, seq_len, self.heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.heads, self.d_k).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / torch.sqrt(self.d_k)
        attention = torch.softmax(scores, dim=-1)
        context = attention @ V

        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        return context @ self.W_o


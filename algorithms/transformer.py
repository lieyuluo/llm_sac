import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, num_layers, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        self.embedding = nn.Linear(input_dim, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, x, decentralized=False, bypass_attention=False):
        x = self.embedding(x)

        if not bypass_attention:
            if decentralized:
                _, seq_len, _ = x.shape
                mask = torch.eye(seq_len, device=x.device)
                attn_mask = mask.masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, 0.0)
                x = self.transformer_encoder(x, mask=attn_mask)
            else:
                x = self.transformer_encoder(x)

        x = self.ln(x)
        return torch.mean(x, dim=1)

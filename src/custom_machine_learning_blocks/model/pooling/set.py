import torch
from torch import nn

class AttentionPooling(nn.Module):

    def __init__(self, dim: int = 128):

        super().__init__()

        # We learn a latent query, for our particular task.
        # NOTE: This is cool, we could likely pass multiple types of 
        # queries to this, which could be task dependent, do not forget this.
        self.pool_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pool_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=4,
            batch_first=True,
        )

    def forward(self, x):

        query = self.pool_query.expand(x.shape[0], -1, -1)

        pooled, _ = self.pool_attention(
            query=query,
            key=x,
            value=x,
        )

        return pooled.squeeze(1)  # (N, D)
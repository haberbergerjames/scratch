import torch
from torch import nn

class SlotAttention(nn.Module):

    def __init__(
        self,
        dim=128,
        heads=4,
        n_slots=64,
        iterations=3,
        epsilon=1e-8,
    ):
        super().__init__()

        assert dim % heads == 0

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.n_slots = n_slots
        self.iterations = iterations
        self.epsilon = epsilon

        self.slots = nn.Parameter(
            torch.randn(1, n_slots, dim) * 0.02
        )

        self.norm_slots = nn.LayerNorm(dim)
        self.norm_tokens = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        self.gru = nn.GRUCell(dim, dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, tokens, slots=None, key_padding_mask=None):
        """
        tokens: (B, N, D)
        key_padding_mask: (B, N), True = masked

        Returns:
            slots: (B, M, D)
            attention: (B, M, N)
        """

        B, N, D = tokens.shape

        if key_padding_mask is None:
            valid = torch.ones(
                B, N, device=tokens.device, dtype=torch.bool
            )
        else:
            valid = ~key_padding_mask

        # Initialize persistent slots
        if slots is None:
            slots = self.slots.expand(B, -1, -1)

        # Normalize only the key pathway.
        # Preserve raw token representations for values.
        k = self.to_k(self.norm_tokens(tokens))
        v = self.to_v(tokens)

        # Split heads
        k = k.reshape(
            B, N, self.heads, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            B, N, self.heads, self.head_dim
        ).transpose(1, 2)

        attention = None

        for _ in range(self.iterations):

            # Normalize current slots before query projection
            q = self.to_q(self.norm_slots(slots))

            q = q.reshape(
                B, self.n_slots, self.heads, self.head_dim
            ).transpose(1, 2)

            # Attention scores: (B, H, M, N)
            scores = torch.matmul(
                q, k.transpose(-1, -2)
            ) * (self.head_dim ** -0.5)

            # Mask invalid tokens
            scores = scores.masked_fill(
                ~valid[:, None, None, :],
                -torch.inf,
            )

            # Handle entirely empty samples
            scores = torch.where(
                valid[:, None, None, :].any(dim=-1, keepdim=True),
                scores,
                torch.zeros_like(scores),
            )

            # Competition between slots for each token
            attention = scores.softmax(dim=2)

            # Remove masked token assignments
            attention = attention * valid[:, None, None, :]

            # Normalize assignments across tokens
            attention = attention / (
                attention.sum(dim=-1, keepdim=True)
                + self.epsilon
            )

            # Aggregate token information
            updates = torch.matmul(attention, v)

            # Merge heads
            updates = updates.transpose(1, 2).reshape(
                B, self.n_slots, D
            )

            # Recurrently update slots
            slots = self.gru(
                updates.reshape(-1, D),
                slots.reshape(-1, D),
            ).reshape(B, self.n_slots, D)

            # Residual MLP
            slots = slots + self.mlp(
                self.norm_mlp(slots)
            )

        return slots, attention

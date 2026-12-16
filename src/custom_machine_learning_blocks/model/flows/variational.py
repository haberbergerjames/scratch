from __future__ import annotations

import torch.nn as nn
from nflows import distributions, flows, transforms


class VariationalFlow(nn.Module):
    def __init__(
        self,
        features: int = 128,
        context_features: int = 128,
        hidden_features: int = 256,
    ) -> None:
        super().__init__()

        self.transform = transforms.CompositeTransform(
            [
                transforms.MaskedAffineAutoregressiveTransform(
                    features=features,
                    hidden_features=hidden_features,
                    context_features=context_features,
                ),
                transforms.RandomPermutation(features=features),
                transforms.MaskedAffineAutoregressiveTransform(
                    features=features,
                    hidden_features=hidden_features,
                    context_features=context_features,
                ),
                transforms.RandomPermutation(features=features),
            ]
        )

        self.base_distribution = distributions.StandardNormal(shape=[features])

        self.flow = flows.Flow(
            transform=self.transform,
            distribution=self.base_distribution,
        )

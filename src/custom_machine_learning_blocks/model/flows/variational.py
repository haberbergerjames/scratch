from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from nflows import distributions, flows, transforms
from nflows.nn import nets


class VariationalFlow(nn.Module):
    """Conditional normalizing flow for irregular/multi-modal posteriors.

    Defaults to Neural Spline Coupling (`PiecewiseRationalQuadraticCouplingTransform`
    with linear tails at `±tail_bound`), where both K-particle sampling (`.inverse`)
    and density evaluation (`.log_prob`) execute in a single parallel GPU pass (~5-10x
    faster than sequential MAF at K=100) with bounded tails that cannot overflow.
    """

    def __init__(
        self,
        features: int = 128,
        context_features: int = 128,
        hidden_features: int = 256,
        *,
        n_layers: int = 4,
        num_bins: int = 8,
        tail_bound: float = 5.0,
        flow_type: str = "spline_coupling",
    ) -> None:
        super().__init__()
        self.flow_type = flow_type

        if flow_type == "spline_coupling":
            layers: list[transforms.Transform] = []
            for i in range(n_layers):
                mask = ((torch.arange(features) + i) % 2).to(dtype=torch.float32)

                def _create_net(
                    in_f: int,
                    out_f: int,
                    _hidden: int = hidden_features,
                    _ctx: int = context_features,
                ) -> nn.Module:
                    return nets.ResidualNet(
                        in_features=in_f,
                        out_features=out_f,
                        hidden_features=_hidden,
                        context_features=_ctx,
                        num_blocks=2,
                        activation=F.gelu,
                    )

                layers.append(
                    transforms.PiecewiseRationalQuadraticCouplingTransform(
                        mask=mask,
                        transform_net_create_fn=_create_net,
                        num_bins=num_bins,
                        tails="linear",
                        tail_bound=tail_bound,
                    )
                )
                layers.append(transforms.RandomPermutation(features=features))
            self.transform = transforms.CompositeTransform(layers)
        elif flow_type == "maf":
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
        else:
            raise ValueError(f"Unknown flow_type: {flow_type!r} (expected 'spline_coupling' or 'maf')")

        self.base_distribution = distributions.StandardNormal(shape=[features])

        self.flow = flows.Flow(
            transform=self.transform,
            distribution=self.base_distribution,
        )

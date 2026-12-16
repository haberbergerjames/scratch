
from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, MutableMapping, Sequence
from typing import TypeVar, overload

import torch
from torch import Tensor, nn


Key = TypeVar("Key", bound=Hashable)


class EmbeddingBagDict(nn.Module, MutableMapping[Key, Tensor]):
    """A trainable hashable-key-to-vector dictionary with embedding-bag lookup.

    table[key]              -> [D]
    table[[key1, key2]]     -> [2, D]
    table([key1, key2])     -> [D]       (one pooled bag)
    table([[...], [...]])   -> [B, D]   (batch of pooled bags)

    Unknown keys map to the trainable default vector.

    New keys append rows. Deleting keys leaves their allocated rows intact,
    preserving all existing indices. Add keys before constructing an
    optimizer whenever possible, because adding keys replaces the parameter.
    """

    __hash__ = object.__hash__

    def __init__(
        self,
        embedding_dim: int,
        entries: Iterable[Key] | MutableMapping[Key, Tensor] = (),
        *,
        default: Tensor | None = None,
        mode: str = "mean",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if mode not in {"sum", "mean", "max"}:
            raise ValueError("mode must be 'sum', 'mean', or 'max'")

        self.embedding_dim = embedding_dim
        self.mode = mode
        self._indices: dict[Key, int] = {}

        initial = torch.empty(1, embedding_dim, device=device, dtype=dtype)
        nn.init.normal_(initial, mean=0.0, std=0.02)

        if default is not None:
            default = torch.as_tensor(default, device=device, dtype=dtype)
            if default.shape != (embedding_dim,):
                raise ValueError(f"embedding must have shape ({embedding_dim},)")
            initial[0].copy_(default)

        self.embedding_bag = nn.EmbeddingBag(
            1,
            embedding_dim,
            mode=mode,
            _weight=initial,
            device=device,
            dtype=dtype,
        )

        if isinstance(entries, MutableMapping):
            for key, value in entries.items():
                self.add(key, value)
        else:
            for key in entries:
                self.add(key)

    @property
    def default(self) -> Tensor:
        return self.embedding_bag.weight[0]

    @default.setter
    def default(self, value: Tensor) -> None:
        with torch.no_grad():
            self.embedding_bag.weight[0].copy_(self._validate_vector(value))

    def _validate_key(self, key: Key) -> Key:
        try:
            hash(key)
        except TypeError as exc:
            raise TypeError("keys must be hashable") from exc
        return key

    def _validate_vector(self, value: Tensor) -> Tensor:
        if not isinstance(value, Tensor):
            value = torch.as_tensor(value)

        if value.shape != (self.embedding_dim,):
            raise ValueError(f"embedding must have shape ({self.embedding_dim},)")

        return value.to(
            device=self.embedding_bag.weight.device,
            dtype=self.embedding_bag.weight.dtype,
        )

    def _resize(self) -> None:
        old = self.embedding_bag

        new = nn.EmbeddingBag(
            old.num_embeddings + 1,
            self.embedding_dim,
            mode=self.mode,
            _weight=torch.empty(
                old.num_embeddings + 1,
                self.embedding_dim,
                device=old.weight.device,
                dtype=old.weight.dtype,
            ),
        )

        with torch.no_grad():
            new.weight[:-1].copy_(old.weight)
            nn.init.normal_(new.weight[-1], mean=0.0, std=0.02)

        self.embedding_bag = new

    def add(self, key: Key, value: Tensor | None = None) -> Tensor:
        key = self._validate_key(key)

        if key in self._indices:
            if value is not None:
                self[key] = value
            return self[key]

        self._resize()
        index = self.embedding_bag.num_embeddings - 1
        self._indices[key] = index

        if value is not None:
            with torch.no_grad():
                self.embedding_bag.weight[index].copy_(
                    self._validate_vector(value)
                )

        return self[key]

    @overload
    def __getitem__(self, key: Key) -> Tensor: ...

    @overload
    def __getitem__(self, key: Sequence[Key]) -> Tensor: ...

    def __getitem__(self, key: Key) -> Tensor:
        key = self._validate_key(key)
        return self.embedding_bag.weight[self._indices.get(key, 0)]

    def lookup(self, keys: Sequence[Key]) -> Tensor:
        return self.embedding_bag.weight.index_select(
            0, self._indices_for(keys)
        )

    def __setitem__(self, key: Key, value: Tensor) -> None:
        key = self._validate_key(key)

        if key not in self._indices:
            self.add(key, value)
            return

        with torch.no_grad():
            self.embedding_bag.weight[self._indices[key]].copy_(
                self._validate_vector(value)
            )

    def __delitem__(self, key: Key) -> None:
        key = self._validate_key(key)

        if key not in self._indices:
            raise KeyError(key)

        del self._indices[key]

    def __iter__(self) -> Iterator[Key]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)

    def _indices_for(self, keys: Sequence[Key]) -> Tensor:
        return torch.tensor(
            [
                self._indices.get(self._validate_key(key), 0)
                for key in keys
            ],
            dtype=torch.long,
            device=self.embedding_bag.weight.device,
        )

    def forward(
        self,
        bags: Sequence[Key] | Sequence[Sequence[Key]],
    ) -> Tensor:
        """Pool one bag or a batch of bags."""

        if not bags:
            raise ValueError("bags must not be empty")

        first = bags[0]

        # A flat sequence represents one bag.
        if not isinstance(first, (list, tuple)):
            indices = self._indices_for(bags)
            offsets = torch.zeros(
                1, dtype=torch.long, device=indices.device
            )
            return self.embedding_bag(indices, offsets).squeeze(0)

        # Nested sequences represent a batch of bags.
        nested = [list(bag) for bag in bags]

        if any(not bag for bag in nested):
            raise ValueError("bags must not contain empty bags")

        flat = [key for bag in nested for key in bag]

        offsets = torch.tensor(
            [
                sum(len(bag) for bag in nested[:i])
                for i in range(len(nested))
            ],
            dtype=torch.long,
            device=self.embedding_bag.weight.device,
        )

        return self.embedding_bag(self._indices_for(flat), offsets)

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, Self, cast

import numpy as np
import optree
import zarr
from imagecodecs.zarr import Qoi, register_codecs
from optree.pytree import PyTreeSpec
from zarr.abc.codec import ArrayBytesCodec, Codec
from zarr.core.dtype import ZDTypeLike
from zarr.storage import StoreLike
from zarr.types import JSON

register_codecs()

ShapeLike = Iterable[int | np.integer[Any]]


@dataclass
class Array:
    shape: ShapeLike
    dtype: ZDTypeLike
    chunks: ShapeLike | Literal["auto"] = "auto"
    shards: ShapeLike | Literal["auto"] | None = None
    compressors: Iterable[Codec] | Literal["auto"] | None = None
    serializer: dict[str, JSON] | ArrayBytesCodec | Literal["auto"] = "auto"

    def __post_init__(self):
        self.shape = (0, *self.shape)

        if self.chunks == "auto":
            self.chunks = (1, *self.shape)

        else:
            self.chunks = self._extend_shape(self.chunks)

        if self.shards is not None and self.shards != "auto":
            self.shards = self._extend_shape(self.shards)

    def _extend_shape(self, part: ShapeLike):
        part = list(part)
        shape = tuple(self.shape)
        part.extend(shape[len(part) :])
        return part


@dataclass
class Image(Array):
    def __post_init__(self):
        super().__post_init__()

        if self.serializer == "auto":
            self.serializer = Qoi()


class Store(ABC):
    @abstractmethod
    def add(self, pair):
        pass

    @abstractmethod
    def mark(self):
        pass


def treespec_names(treespec: PyTreeSpec):
    paths = optree.treespec_paths(treespec)

    names = []
    for path in paths:
        name = "/".join(str(name) for name in path)
        name = "data/" + name

        names.append(name)

    return names


def group_structure(group: zarr.Group):
    treespec = {}

    for key in group.array_keys():
        treespec[key] = optree.treespec.leaf()

    for key in group.group_keys():
        treespec[key] = group_structure(group.get_group(key))

    if len(treespec.values()) > 0:
        return optree.treespec.dict(treespec)

    return None


class ZarrStore(Store):
    def __init__(self, store: StoreLike):
        self.group = zarr.group(store)

        self.treespec = group_structure(self.group)

        if self.treespec is None:
            self.group.update_attributes({"length": 0, "episode_ends": []})

        self.length = cast(int, self.group.attrs["length"])

    @classmethod
    def create(cls, store: StoreLike, args: Any) -> Self:
        store = cls(store)

        leaves, treespec = optree.tree_flatten(args)
        names = treespec_names(treespec)

        for name, rest in zip(names, leaves):
            store.group.create_array(name, **vars(rest))

        return store

    def add(self, pair: Any) -> None:
        leaves, treespec = optree.tree_flatten(pair)

        if self.treespec is None:
            self.treespec = treespec

        elif treespec != self.treespec:
            raise ValueError

        names = treespec_names(treespec)

        for name, x in zip(names, leaves):
            z = self.group.get_array(name)
            z.append(x)

            length = x.shape[0]

        self.length += length

    def mark(self) -> None:
        ends = cast(list[int], self.group.attrs["episode_ends"])
        ends.append(self.length)

        self.group.update_attributes({"episode_ends": ends})


class Recorder:
    def __init__(self, store: Store):
        self.store = store

    def add_episodes(self, pairs):
        for pair in pairs:
            self.store.add(pair)

        self.store.mark()

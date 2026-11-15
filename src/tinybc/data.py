import base64
import pickle
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, cast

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

        if "treespec" in self.group.attrs:
            self.treespec = pickle.loads(
                base64.b64decode(cast(str, self.group.attrs["treespec"]))
            )

        else:
            self.treespec = None

            self.group.update_attributes({"length": 0, "episode_ends": []})

        self.length = cast(int, self.group.attrs["length"])

    def create(self, args: Any):
        leaves, treespec = optree.tree_flatten(args)
        names = treespec_names(treespec)

        array_leaves = []
        for name, rest in zip(names, leaves):
            z = self.group.create_array(name, **vars(rest))
            array_leaves.append(z)

        self.group.update_attributes(
            {"treespec": base64.b64encode(pickle.dumps(treespec)).decode("ascii")}
        )

    def add(self, pair: Any) -> None:
        leaves, treespec = optree.tree_flatten(pair)

        if self.treespec is None:
            self.treespec = treespec

        elif treespec != self.treespec:
            raise ValueError

        names = treespec_names(treespec)

        for name, x in zip(names, leaves):
            z = self.group.get_array(name)
            z.append(x[None, ...])

        self.length += 1

    def mark(self) -> None:
        ends = cast(list[int], self.group.attrs["episode_ends"])
        ends.append(self.length)

        self.group.update_attributes({"episode_ends": ends})

    def iter(self):
        if self.treespec is None:
            return

        names = treespec_names(self.treespec)

        leaves = []
        for name in names:
            z = self.group.get_array(name)
            leaves.append(z)

        arrays = optree.tree_unflatten(self.treespec, leaves)

        for i in range(self.length):
            yield optree.tree_map(lambda z, i=i: z[i], arrays)


class Recorder:
    def __init__(self, store: Store):
        self.store = store

    def add_episodes(self, pairs):
        for pair in pairs:
            self.store.add(pair)

        self.store.mark()

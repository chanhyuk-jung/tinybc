import base64
import itertools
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
            self.chunks = (1, *self.shape[1:])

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

            names = treespec_names(self.treespec)

            leaves = [self.group.get_array(name) for name in names]
            self.arrays = optree.tree_unflatten(self.treespec, leaves)

        else:
            self.treespec = None
            self.arrays = None

            self.group.update_attributes({"episode_ends": []})

        if len(self.episode_ends) > 0:
            self.length = self.episode_ends[-1]
        else:
            self.length = 0

    def create(self, args: Any) -> None:
        leaves, treespec = optree.tree_flatten(args)
        self.treespec = treespec

        names = treespec_names(treespec)

        array_leaves = []
        for name, rest in zip(names, leaves):
            z = self.group.create_array(name, **vars(rest))
            array_leaves.append(z)

        self.arrays = optree.tree_unflatten(treespec, array_leaves)

        self.group.update_attributes(
            {"treespec": base64.b64encode(pickle.dumps(treespec)).decode("ascii")}
        )

    def add(self, pair: Any) -> None:
        if self.treespec is not None:
            leaves = optree.tree_leaves(pair)
            names = treespec_names(self.treespec)

            for name, x in zip(names, leaves):
                z = self.group.get_array(name)
                z.append(x[None, ...])

            self.length += 1

    def write_episode(self, episode: Any) -> None:
        for batch in itertools.batched(episode, 512):
            if self.treespec is not None:
                names = treespec_names(self.treespec)

                stacks = []

                for pair in batch:
                    leaves = optree.tree_leaves(pair)

                    for i, x in enumerate(leaves):
                        if len(stacks) < (i + 1):
                            stacks.append([])

                        stacks[i].append(x)

                stacks = [np.stack(stack) for stack in stacks]

                batch = optree.tree_unflatten(self.treespec, stacks)
                leaves = optree.tree_leaves(batch)

                for name, x in zip(names, leaves):
                    z = self.group.get_array(name)
                    z.append(x)

                self.length += x.shape[0]

        self.mark()

    @property
    def episode_ends(self):
        ends = cast(list[int], self.group.attrs["episode_ends"])
        return ends

    @episode_ends.setter
    def episode_ends(self, ends: list[int]):
        self.group.update_attributes({"episode_ends": ends})

    def mark(self) -> None:
        ends = self.episode_ends

        if len(ends) == 0:
            return

        if self.length > ends[-1]:
            ends.append(self.length)

            self.episode_ends = ends

    def prune(self) -> None:
        if self.treespec is not None and len(self.episode_ends) > 0:
            names = treespec_names(self.treespec)

            length = self.episode_ends[-1]

            for name in names:
                z = self.group.get_array(name)
                z.resize((length, *z.shape[1:]))

            self.length = length

    def __getitem__(self, index: int | slice):
        if self.treespec is None:
            raise IndexError

        names = treespec_names(self.treespec)

        leaves = []
        for name in names:
            z = self.group.get_array(name)
            leaves.append(z)

        arrays = optree.tree_unflatten(self.treespec, leaves)

        return optree.tree_map(lambda z: z[index], arrays)

    def __len__(self):
        return self.length

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

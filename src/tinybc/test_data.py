import numpy as np
from imagecodecs.zarr import Jpeg
from numpy.typing import NDArray
from zarr.storage import MemoryStore

from .data import Array, Image, ZarrStore


def random_image(
    length: int, height: int = 64, width: int = 64, channels: int = 3
) -> NDArray[np.uint8]:
    x = np.random.rand(length, height, width, channels) * 255
    img = x.astype(np.uint8)
    return img


def test_zarrstore():
    arr = Array(
        shape=(2, 7),
        dtype=np.float32,
        chunks=(1, 1),
        shards=(4,),
    )

    img = Image(
        shape=(48, 64, 3),
        dtype=np.uint8,
        chunks=(1, 4),
        shards=(4, 96),
        serializer=Jpeg(level=95),
    )

    store = ZarrStore.create(
        MemoryStore(),
        {
            "obs": {"qpos": arr, "images": {"wrist": img}},
            "actions": {"qpos": arr},
        },
    )

    episode = []

    for _ in range(3):
        x = np.random.randn(4, 2, 7)
        img = random_image(4, height=48, width=64)

        pair = {
            "obs": {"qpos": x, "images": {"wrist": img}},
            "actions": {"qpos": x},
        }

        episode.append(pair)
        store.add(pair)

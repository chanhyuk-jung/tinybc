import numpy as np
from imagecodecs import webp_decode, webp_encode
from imagecodecs.zarr import Webp
from numpy.typing import NDArray
from zarr.storage import MemoryStore

from .data import Array, Image, ZarrStore


def random_image(
    height: int = 64, width: int = 64, channels: int = 3
) -> NDArray[np.uint8]:
    x = np.random.rand(height, width, channels) * 255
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
        serializer=Webp(level=90),
    )

    store = ZarrStore(
        MemoryStore(),
    )

    store.create(
        {
            "obs": {"qpos": arr, "images": {"wrist": img}},
            "actions": {"qpos": arr},
        }
    )

    episodes = []
    for _ in range(3):
        for _ in range(4):
            x = np.random.randn(2, 7)
            img = random_image(height=48, width=64)

            pair = {
                "obs": {"qpos": x, "images": {"wrist": img}},
                "actions": {"qpos": x},
            }

            store.add(pair)

            episodes.append(pair)

        store.mark()

    for data, desired in zip(store.iter(), episodes):
        np.testing.assert_allclose(data["obs"]["qpos"], desired["obs"]["qpos"])

        img = desired["obs"]["images"]["wrist"]
        img = webp_decode(webp_encode(img, level=90))

        np.testing.assert_allclose(data["obs"]["images"]["wrist"], img)

        np.testing.assert_allclose(data["actions"]["qpos"], desired["actions"]["qpos"])

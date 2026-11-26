import numpy as np
from imagecodecs import jpeg_decode, jpeg_encode
from imagecodecs.zarr import Jpeg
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
        chunks=(1,),
        shards=(4, 96),
        serializer=Jpeg(),
    )

    store = ZarrStore(
        MemoryStore(),
    )

    store.create(
        {
            "obs": {
                "qpos": arr,
                "images": [
                    img,
                ],
            },
            "actions": {"qpos": (arr,)},
        }
    )

    episodes = []
    for _ in range(3):
        for _ in range(4):
            x = np.random.randn(2, 7)
            img = random_image(height=48, width=64)

            pair = {
                "obs": {
                    "qpos": x,
                    "images": [
                        img,
                    ],
                },
                "actions": {"qpos": (x,)},
            }

            store.add(pair)
            episodes.append(pair)

        store.mark()

    for data, desired in zip(store, episodes):
        np.testing.assert_allclose(data["obs"]["qpos"][0], desired["obs"]["qpos"][0])

        img = desired["obs"]["images"][0]
        img = jpeg_decode(jpeg_encode(img))
        np.testing.assert_allclose(data["obs"]["images"][0], img)

        np.testing.assert_allclose(data["actions"]["qpos"], desired["actions"]["qpos"])

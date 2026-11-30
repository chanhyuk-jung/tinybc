import asyncio
import itertools
import json
from collections import deque

import numpy as np
import websockets
from imagecodecs.zarr import Jpeg
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation as R
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed, ConnectionClosedError

from tinybc.data import Array, Image, ZarrStore
from tinybc.followers import Follower
from tinybc.robots.piper import BimanualPiper
from tinybc.robots.solvers import DynamicsSolver


def to_robot_frame(m: NDArray) -> NDArray[np.float64]:
    x, y, z = m[:3, -1]
    m[:3, -1] = np.array([-z, -x, y])

    A = np.array(
        [
            [0, -1, 0],
            [-1, 0, 0],
            [0, 0, -1],
        ]
    ).T

    m[:3, :3] = A.T @ m[:3, :3] @ A

    return m


def inverse_frame(m):
    r = m[:3, :3]
    t = m[:3, -1]

    m[:3, -1] = -r.T @ t
    m[:3, :3] = r.T

    return m


def parse_pose(pose):
    position = pose["position"]
    quaternion = pose["quaternion"]

    frame = np.eye(4)
    frame[:3, -1] = position
    frame[:3, :3] = R.from_quat(quaternion).as_matrix()

    dframe = np.zeros((4, 4))

    if "velocity" in pose:
        dframe[:3, -1] = pose["velocity"]
        dframe[3, -1] = 1

    if "angular_velocity" in pose:
        dframe[:3, :3] = R.from_euler("xyz", pose["angular_velocity"]).as_matrix()

    return frame, dframe


async def keepalive(websocket, ping_interval=20):
    for ping in itertools.count():
        await asyncio.sleep(ping_interval)
        try:
            await websocket.send(json.dumps({"ping": ping}))
        except ConnectionClosed:
            break


def cli(
    left: int,
    right: int,
    top: int,
    path: str,
    left_can: str = "can0",
    right_can: str = "can1",
    name: str = "piper",
    iters: int = 1,
    hz: int = 30,
    port: int = 8765,
):
    piper = BimanualPiper(left_can, right_can, name, hz=200)
    follower = Follower(piper, hz=hz)

    follower.add_camera("left", index=left)
    follower.add_camera("right", index=right)
    follower.add_camera("right", index=top)

    zarr_store = ZarrStore(path)

    if zarr_store.treespec is None:
        zarr_store.create(
            {
                "info": {
                    "dt": Array(
                        (1,),
                        np.float64,
                        chunks=(1024,),
                        shards=(8192,),
                    ),
                },
                "obs": {
                    "qpos": Array((7,), np.float64, shards=(1024,)),
                    "qvel": Array((7,), np.float64, shards=(1024,)),
                    "images": {
                        "left": Image(
                            (480, 640, 3),
                            np.uint8,
                            serializer=Jpeg(level=95),
                            shards=(64,),
                        ),
                        "right": Image(
                            (480, 640, 3),
                            np.uint8,
                            serializer=Jpeg(level=95),
                            shards=(64,),
                        ),
                        "top": Image(
                            (480, 640, 3),
                            np.uint8,
                            serializer=Jpeg(level=95),
                            shards=(64,),
                        ),
                    },
                },
                "actions": Array((7,), np.float64, shards=(1024,)),
            }
        )

    episode = deque()

    def record(fn):
        def wrapper(qpos, dt):
            obs, info = fn(qpos, dt)

            sample = {
                "actions": qpos,
                "obs": obs,
                "info": {"dt": np.array([info["dt"]])},
            }

            episode.append(sample)

            return obs, info

        return wrapper

    follower.step = record(follower.step)
    follower.start_thread()

    piper.move_to_home()

    solver = {
        "left": DynamicsSolver(
            "piper", effector_name="gripper_tcp", rot_weight=0.05, iters=iters
        ),
        "right": DynamicsSolver(
            "piper", effector_name="gripper_tcp", rot_weight=0.05, iters=iters
        ),
    }

    active = None

    async def handler(websocket: ServerConnection):
        nonlocal episode, active

        state = "waiting"

        robot_frame = {"left": np.eye(4), "right": np.eye(4)}
        anchor = {"left": np.eye(4), "right": np.eye(4)}

        keepalive_task = asyncio.create_task(keepalive(websocket))

        try:
            async for message in websocket:
                data = json.loads(message)

                event = data.get("type")

                if event == "ping":
                    continue

                if event == "init":
                    follower.update_hz(data["hz"])
                    state = "ready"

                elif state == "ready" and event == "start" and active == None:
                    for hand in ["left", "right"]:
                        if hand not in data:
                            continue

                    state = "recording"
                    active = websocket

                elif state == "recording" and active == websocket:
                    for hand in ["left", "right"]:
                        if hand not in data:
                            continue

                    if event == "save":
                        state = "saving"

                    elif event == "cancel":
                        state = "canceling"

                await websocket.send(json.dumps({"type": "state", "state": state}))

                if event == "start":
                    states = piper.read_states()

                    for hand in ["left", "right"]:
                        if hand == "left":
                            start = 0
                            end = 7
                        elif hand == "right":
                            start = 7
                            end = -1

                        solver[hand].set_qpos(states["qpos"][start:end])
                        solver[hand].set_qvel(states["qvel"][start:end])

                        robot_frame[hand] = solver[hand].forward()

                        frame, _ = parse_pose(data[hand])
                        anchor[hand] = to_robot_frame(frame)

                elif event == "record":
                    actions = []

                    for hand in ["left", "right"]:
                        pose = data[hand]

                        frame, dframe = parse_pose(pose)
                        frame = to_robot_frame(frame)

                        if dframe[3, -1] == 1:
                            dframe = to_robot_frame(dframe)
                            vel = dframe[:3, -1]
                        else:
                            vel = None

                        frame[:3, -1] = (
                            frame[:3, -1]
                            - anchor[hand][:3, -1]
                            + robot_frame[hand][:3, -1]
                        )
                        frame[:3, :3] = (
                            robot_frame[hand][:3, :3]
                            @ anchor[hand][:3, :3].T
                            @ frame[:3, :3]
                        )

                        qpos = solver[hand].inverse(frame, vel=vel, dt=data["delta"])
                        trigger = data[hand]["trigger"]["value"]

                        actions.append(np.append(qpos, trigger))

                    follower.append(np.concatenate(actions), dt=data["delta"])

                elif event == "save":
                    follower.pause()

                    zarr_store.write_episode(episode)
                    episode.clear()

                    state = "ready"
                    await websocket.send(json.dumps({"type": "state", "state": state}))

                    active = None

                elif event == "cancel":
                    follower.pause()
                    episode.clear()

                    state = "ready"
                    await websocket.send(json.dumps({"type": "state", "state": state}))

                    active = None

        except ConnectionClosedError:
            if active == websocket:
                active = None

        finally:
            keepalive_task.cancel()

    stop_request = asyncio.Event()

    async def serve():
        async with await websockets.serve(handler, "0.0.0.0", port):
            print(f"Server running on ws://0.0.0.0:{port}")

            await stop_request.wait()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        follower.stop_thread()

        stop_request.set()


if __name__ == "__main__":
    import tyro

    tyro.cli(cli)

import asyncio
import itertools
import json
from collections import deque

import numpy as np
import websockets
from imagecodecs.zarr import Jpeg
from numpy.typing import NDArray
from rich import box, print
from rich.panel import Panel
from rich.table import Table
from scipy.spatial.transform import Rotation as R
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed, ConnectionClosedError

from .data import Array, Image, ZarrStore
from .followers import Follower
from .robots.piper import BimanualPiper, Piper
from .robots.solvers import DynamicsSolver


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
    urdf: str,
    task_frame: str,
    path: str,
    name: str,
    left: str | None = None,
    right: str | None = None,
    cameras: list[tuple[str, int | str]] | None = None,
    control_hz: int = 100,
    iters: int = 4,
    default_record_hz: int = 30,
    port: int = 8765,
):
    hands = []
    if left is not None:
        hands.append("left")

    if right is not None:
        hands.append("right")

    if len(hands) == 0:
        raise ValueError("no can bus channel received")

    elif len(hands) == 1:
        robot = Piper(right, name, version="v189", hz=control_hz)

    else:
        robot = BimanualPiper(left, right, name, version="v189", hz=control_hz)

    follower = Follower(robot, hz=default_record_hz)

    if cameras is None:
        cameras = []

    for key, index in cameras:
        follower.add_camera(key, index=index)

    zarr_store = ZarrStore(path)

    if zarr_store.treespec is None:
        treespec = {
            "info": {
                "dt": Array(
                    (1,),
                    np.float64,
                    chunks=(1024,),
                    shards=(8192,),
                ),
            },
            "obs": {
                "images": {},
                "qpos": Array((7,), np.float64, shards=(1024,)),
                "qvel": Array((7,), np.float64, shards=(1024,)),
            },
            "actions": Array((7,), np.float64, shards=(1024,)),
        }

        images = {}
        for key, _ in cameras:
            images[key] = Image(
                (480, 640, 3),
                np.uint8,
                serializer=Jpeg(level=95),
                shards=(64,),
            )

        if len(cameras) > 0:
            treespec["obs"]["images"] = images

        zarr_store.create(treespec)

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

    robot.move_to_home()

    solvers = {}
    for hand in hands:
        solvers[hand] = DynamicsSolver(
            urdf, effector_name=task_frame, rot_weight=0.05, iters=iters
        )

    active = None

    async def handler(websocket: ServerConnection):
        nonlocal episode, active

        state = "waiting"

        anchors = {hand: np.eye(4) for hand in hands}
        robot_frames = {hand: np.eye(4) for hand in hands}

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
                    missing = []
                    for hand in hands:
                        if hand not in data:
                            missing.append(hand)

                    if len(missing) > 0:
                        continue

                    state = "recording"
                    active = websocket

                elif state == "recording" and active == websocket:
                    missing = []
                    for hand in hands:
                        if hand not in data:
                            missing.append(hand)

                    if len(missing) > 0:
                        continue

                    if event == "save":
                        state = "saving"

                    elif event == "cancel":
                        state = "canceling"

                await websocket.send(json.dumps({"type": "state", "state": state}))

                if event == "start":
                    states = robot.read_states()

                    for hand, qpos, qvel in zip(
                        hands,
                        np.split(states["qpos"], len(hands)),
                        np.split(states["qvel"], len(hands)),
                    ):
                        solver = solvers[hand]
                        solver.set_qpos(qpos)
                        solver.set_qvel(qvel)

                        robot_frames[hand] = solver.forward()

                        frame, _ = parse_pose(data[hand])
                        anchors[hand] = to_robot_frame(frame)

                elif event == "record":
                    actions = []
                    for hand in hands:
                        pose = data[hand]

                        frame, dframe = parse_pose(pose)
                        frame = to_robot_frame(frame)

                        if dframe[3, -1] == 1:
                            dframe = to_robot_frame(dframe)
                            vel = dframe[:3, -1]
                        else:
                            vel = None

                        anchor = anchors[hand]
                        robot_frame = robot_frames[hand]

                        frame[:3, -1] = (
                            frame[:3, -1] - anchor[:3, -1] + robot_frame[:3, -1]
                        )
                        frame[:3, :3] = (
                            robot_frame[:3, :3] @ anchor[:3, :3].T @ frame[:3, :3]
                        )

                        solver = solvers[hand]
                        qpos = solver.inverse(frame, vel=vel, dt=data["delta"])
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
            table = Table(show_header=False, box=box.MINIMAL)
            table.add_row("Websocket", f"ws://localhost:{port}")

            table.add_row("", "")

            if left is not None:
                table.add_row("left can", left)
            table.add_row("right can", right)

            if len(cameras) > 0:
                table.add_row("", "")

            for key, index in cameras:
                table.add_row(f"{key} camera", f"{index}")

            print(
                Panel(
                    table,
                    title=f"[bold]tinybc-record[/bold] [dim](listening *:{port})[/dim]",
                    expand=False,
                )
            )

            await stop_request.wait()

    try:
        asyncio.run(serve())

    except KeyboardInterrupt:
        follower.stop_thread()

        stop_request.set()


def main():
    import tyro

    tyro.cli(cli)

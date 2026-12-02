"""Read the Go2's LiDAR and front camera over DDS.

The LiDAR uses the PointCloud2 message of the robot's rt/utlidar/cloud topic. Check the topic and
its frame on a real robot, as we couldn't find them documented.

The camera topic only exists in our simulator. On the real robot, images come from the SDK's
VideoClient as JPEG (see its example/go2/front_camera), so that needs its own `Camera`.
"""

# No `from __future__ import annotations` here: DDS message classes need their real types.
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any

import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types
import numpy as np
from cyclonedds.idl import IdlStruct
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

from romulus.interfaces import PointCloud, RGBDFrame

LIDAR_TOPIC = "rt/utlidar/cloud"
SIM_CAMERA_TOPIC = "rt/sim/front_camera/image_raw"

_FLOAT32 = 7  # sensor_msgs/PointField
_XYZ_STEP = 12


@dataclass
@annotate.final
@annotate.autoid("sequential")
class Image_(IdlStruct, typename="sensor_msgs.msg.dds_.Image_"):
    """sensor_msgs/Image, which the Unitree SDK doesn't provide."""

    header: Header_
    height: types.uint32
    width: types.uint32
    encoding: str
    is_bigendian: types.uint8
    step: types.uint32
    data: types.sequence[types.uint8]


def _header(stamp: float, frame: str) -> Header_:
    sec = int(stamp)
    return Header_(stamp=Time_(sec=sec, nanosec=int((stamp - sec) * 1e9)), frame_id=frame)


def _stamp(header: Header_) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def encode_cloud(stamp: float, points: np.ndarray) -> PointCloud2_:
    fields = [
        PointField_(name=name, offset=offset, datatype=_FLOAT32, count=1)
        for name, offset in (("x", 0), ("y", 4), ("z", 8))
    ]
    return PointCloud2_(
        header=_header(stamp, "radar"),
        height=1,
        width=len(points),
        fields=fields,
        is_bigendian=False,
        point_step=_XYZ_STEP,
        row_step=_XYZ_STEP * len(points),
        data=list(points.astype(np.float32).tobytes()),
        is_dense=True,
    )


def decode_cloud(message: PointCloud2_) -> PointCloud:
    """Accept any layout with x, y and z, as a real driver may also send other fields."""
    offsets = {field.name: field.offset for field in message.fields}
    columns = [
        np.ndarray(
            message.width,
            dtype=np.float32,
            buffer=bytes(message.data),
            offset=offsets[name],
            strides=message.point_step,
        )
        for name in ("x", "y", "z")
    ]
    return PointCloud(stamp=_stamp(message.header), points=np.column_stack(columns))


def encode_color(stamp: float, rgb: np.ndarray) -> Image_:
    height, width, _ = rgb.shape
    return Image_(
        header=_header(stamp, "front_camera"),
        height=height,
        width=width,
        encoding="rgb8",
        is_bigendian=0,
        step=width * 3,
        data=list(rgb.tobytes()),
    )


def decode_color(message: Image_) -> np.ndarray:
    shape = (message.height, message.width, 3)
    return np.frombuffer(bytes(message.data), dtype=np.uint8).reshape(shape)


class _Latest:
    """Keeps the newest message of a topic. Older ones are dropped, as for any live sensor."""

    def __init__(self, topic: str, message_type: Any) -> None:
        self._lock = Lock()
        self._message = None
        self.received_at: float | None = None
        """When the newest message arrived, on the time.monotonic() clock."""
        self._subscriber = ChannelSubscriber(topic, message_type)
        self._subscriber.Init(self._receive, 1)

    def _receive(self, message: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self._message, self.received_at = message, now

    def get(self) -> Any:
        with self._lock:
            return self._message

    def get_with_time(self) -> tuple[Any, float | None]:
        with self._lock:
            return self._message, self.received_at


class DdsLidar:
    """Requires DDS to be initialized first, which creating a UnitreeRobot does."""

    def __init__(self, topic: str = LIDAR_TOPIC) -> None:
        self._latest = _Latest(topic, PointCloud2_)
        self._message = None
        self._cloud: PointCloud | None = None

    def scan(self) -> PointCloud | None:
        message, received_at = self._latest.get_with_time()
        # Only decode a new scan, as callers may poll faster than the LiDAR's 11 Hz.
        if message is not self._message:
            self._message = message
            cloud = decode_cloud(message)
            self._cloud = PointCloud(cloud.stamp, cloud.points, received_at=received_at)
        return self._cloud


class DdsCamera:
    """Requires DDS to be initialized first. Frames have no depth: the Go2 has no depth camera."""

    def __init__(self, topic: str = SIM_CAMERA_TOPIC) -> None:
        self._latest = _Latest(topic, Image_)
        self._message = None
        self._frame: RGBDFrame | None = None

    def frame(self) -> RGBDFrame | None:
        message = self._latest.get()
        # Decoding an image is slow, so only do it for a new one.
        if message is not self._message:
            self._message = message
            self._frame = RGBDFrame(stamp=_stamp(message.header), rgb=decode_color(message))
        return self._frame

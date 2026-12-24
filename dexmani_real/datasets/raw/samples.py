"""Raw 原生流的时间与来源约束。流按需校验，不要求每轮启用所有传感器。"""

from collections.abc import Collection

import numpy as np

from dexmani_real.datasets.raw.schema import JOINT_NAMES, RawDataError, json_metadata
from dexmani_real.observations.streams import CLOUD_DTYPE, RGBD_FRAME_FIELDS, VR_DTYPE
from dexmani_real.robots.xarm7.protocol import ARM_STATE_DTYPE
from dexmani_real.robots.xhand.feedback import HAND_STATE_DTYPE, WARNING_DTYPE
from dexmani_real.utils.shared_memory import SAMPLE_HEADER

# 触觉载荷大，读取时只选实际使用的通道。其余字段按设备发布时的类型与维度核对。
STREAM_DTYPES = {
    "arm": ARM_STATE_DTYPE,
    "hand": HAND_STATE_DTYPE,
    "camera": RGBD_FRAME_FIELDS,
    "vr": VR_DTYPE,
    "cloud": CLOUD_DTYPE,
    "overcurrent": WARNING_DTYPE,
}


def validate_layout(name: str, dtype: np.dtype, *, tactile: Collection[str] = ()) -> None:
    """先核对结构再索引。浮点时间可能含 NaN，关节列也不能靠广播补足。"""
    expected = STREAM_DTYPES[name]
    recorded = dtype.names or ()
    for key, kind in SAMPLE_HEADER:
        if key not in recorded or dtype[key] != np.dtype(kind):
            raise RawDataError(f"invalid {name}.{key} layout")
    for key in expected.names or ():
        if key.startswith("tactile_") and key not in tactile:
            continue
        if key not in recorded or dtype[key] != expected[key]:
            raise RawDataError(f"invalid {name}.{key} layout")


def validate_timing(name: str, rows: np.ndarray, ticks: np.ndarray) -> None:
    """来源时间可重复。序号从 1 开始，0 只表示本拍尚未收到任何样本。"""
    if not len(rows):
        if name == "overcurrent":
            return
        raise RawDataError(f"empty {name} stream")
    sequence = rows["sequence"]
    stamps = rows["recv_ts_ns" if name == "vr" else "timestamp_ns"].astype(np.int64)
    available = rows["available_ns"]
    if (
        sequence[0] <= 0
        or (np.diff(sequence) != 1).any()
        or (stamps <= 0).any()
        or (stamps[1:] < stamps[:-1]).any()
        or (stamps > available).any()
        or (available[1:] < available[:-1]).any()
    ):
        raise RawDataError(f"invalid {name} sequence or timestamps")
    if name == "overcurrent":
        # 告警是异步事件，不随每拍冻结。请求编号为 0 表示独立采样期间发现。
        if (rows["request_id"] < 0).any():
            raise RawDataError("invalid overcurrent event")
        return

    latest = ticks[name + "_sequence"]
    if (
        (latest[1:] < latest[:-1]).any()
        or latest[0] < sequence[0]
        or latest[-1] > sequence[-1]
        or (available[latest - sequence[0]] > ticks["cutoff_ns"]).any()
    ):
        raise RawDataError(f"{name} samples outside recorded tick cutoff")


def validate_joint_feedback(name: str, rows: np.ndarray, ticks: np.ndarray, metadata) -> None:
    names = json_metadata(metadata, f"{name}_joint_names")
    if metadata["joint_units"] != "rad" or names != list(JOINT_NAMES[name]):
        raise RawDataError(f"invalid {name} joint order or units")
    # 求解用的实测可以晚于冻结时刻。没有进入求解的等待拍允许没有实测序号。
    control = ticks[f"control_{name}_sequence"]
    outside = (control < ticks[f"{name}_sequence"]) | (control > rows["sequence"][-1])
    if (outside & (control != 0)).any():
        raise RawDataError(f"invalid {name} control sample")
    if name == "hand":
        # 各指可以沿用更早的值，但不能带入查询之后才获得的触觉。
        for field in rows.dtype.names or ():
            if not (field.startswith("tactile_") and field.endswith("_timestamp_ns")):
                continue
            if (rows[field] > rows["timestamp_ns"][:, None]).any():
                raise RawDataError(f"{field} exceeds hand feedback time")


def validate_cloud_source(rows: np.ndarray, camera: np.ndarray) -> None:
    """录制开始时可能仍缓存更早的点云。只核对文件中存在的原始相机帧。"""
    source = rows["sequence_id"] - camera["sequence"][0]
    match = (source >= 0) & (source < len(camera))
    frames = camera[source[match]]
    if (
        not np.array_equal(rows["timestamp_ns"][match], frames["timestamp_ns"])
        or (rows["available_ns"][match] < frames["available_ns"]).any()
    ):
        raise RawDataError("object_pointcloud timestamp disagrees with camera source")


def read_cloud_rows(dataset, indices):
    """HDF5 要求索引严格递增。连续批次直接切片，稀疏或复用行只读一次。"""
    if np.ndim(indices) == 0:
        return dataset[int(indices)]
    if indices.ndim == 1 and len(indices) and (np.diff(indices) == 1).all():
        return dataset[indices[0] : indices[-1] + 1]
    unique, inverse = np.unique(indices, return_inverse=True)
    if len(unique) and unique[-1] - unique[0] + 1 == len(unique):
        selected = dataset[unique[0] : unique[-1] + 1]
    else:
        selected = dataset[unique] if len(unique) else dataset[:0]
    return selected[inverse.reshape(indices.shape)]

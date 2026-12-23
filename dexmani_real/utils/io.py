"""实验产物的原子写入与发布。"""

import ctypes
import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from numbers import Integral, Real
from pathlib import Path
from typing import IO, Literal

import numpy as np

logger = logging.getLogger(__name__)


def publish(src: str | Path, dst: str | Path) -> Path:
    """Linux 上原子发布到未占用的同文件系统目标。"""
    source = Path(src)
    target = Path(dst)
    source_bytes, target_bytes = os.fsencode(source), os.fsencode(target)
    if b"\0" in source_bytes or b"\0" in target_bytes:
        raise ValueError("embedded null byte")
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    # AT_FDCWD = -100，RENAME_NOREPLACE = 1。
    if rename(-100, source_bytes, -100, target_bytes, 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))
    return target


@contextmanager
def atomic_file(
    target: Path, mode: Literal["w", "wb", "w+b"], *, overwrite: bool, check_abort: Callable[[], None] | None = None
) -> Iterator[IO]:
    """先写同目录临时文件，正常关闭后再按覆盖策略发布。"""
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=target.parent)
    try:
        with os.fdopen(fd, mode, encoding="utf-8" if mode == "w" else None) as stream:
            yield stream
        if check_abort is not None:
            check_abort()
        if overwrite:
            os.replace(temporary, target)
        else:
            publish(temporary, target)
    except BaseException:
        try:
            Path(temporary).unlink(missing_ok=True)
        except BaseException:
            logger.exception("Temporary file cleanup also failed: %s", temporary)
        raise


def config_values(value):
    """在归档边界将实验配置中的实数和向量转换成 JSON、YAML 共用的值。"""
    if isinstance(value, dict):
        return {key: config_values(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return config_values(value.tolist())
    if isinstance(value, (tuple, list)):
        return [config_values(item) for item in value]
    if isinstance(value, Real) and not isinstance(value, bool):
        return int(value) if isinstance(value, Integral) else float(value)
    return value


def write_yaml(obj: object, path: str | Path) -> Path:
    import yaml

    target = Path(path)
    with atomic_file(target, "w", overwrite=True) as stream:
        yaml.safe_dump(obj, stream, allow_unicode=True, sort_keys=False)
    return target


def write_json(
    obj: object, path: str | Path, *, overwrite: bool = True, check_abort: Callable[[], None] | None = None
) -> Path:
    """流式写入同目录临时文件，关闭并检查取消后原子发布。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(target, "w", overwrite=overwrite, check_abort=check_abort) as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return target

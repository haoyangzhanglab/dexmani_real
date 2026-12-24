import ctypes
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

from dexmani_real.utils import logger, require


def publish(src: str | Path, dst: str | Path) -> Path:
    """Linux 上原子发布到未占用的同文件系统目标。"""
    source, target = Path(src), Path(dst)
    source_bytes, target_bytes = os.fsencode(source), os.fsencode(target)
    require(b"\x00" not in source_bytes and b"\x00" not in target_bytes, "embedded null byte")
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    # AT_FDCWD = -100，RENAME_NOREPLACE = 1。
    if rename(-100, source_bytes, -100, target_bytes, 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))
    return target


@contextmanager
def atomic_file(target, mode, *, overwrite, check_abort=None):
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
        except BaseException:  # noqa: BLE001 — 保留引发回滚的原异常。
            logger.exception("Temporary file cleanup also failed: %s", temporary)
        raise


def write_yaml(obj: object, path: str | Path) -> Path:
    target = Path(path)
    with atomic_file(target, "w", overwrite=True) as stream:
        yaml.safe_dump(obj, stream, allow_unicode=True, sort_keys=False)
    return target


def write_json(obj, path, *, overwrite=True, check_abort=None):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(target, "w", overwrite=overwrite, check_abort=check_abort) as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return target

import ctypes
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from dexmani_real.utils import logger, require

def publish(src: str | Path, dst: str | Path) -> None:
    source_bytes, target_bytes = os.fsencode(src), os.fsencode(dst)
    require(b"\x00" not in source_bytes and b"\x00" not in target_bytes, "embedded null byte")

    # 用 RENAME_NOREPLACE 将检查重名和发布合为一次原子操作。
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    if rename(-100, source_bytes, -100, target_bytes, 1) != 0:  # AT_FDCWD = -100，RENAME_NOREPLACE = 1。
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(dst))

@contextmanager
def atomic_file(target, mode, *, overwrite, check_abort=None):
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=target.parent)
    try:
        with os.fdopen(fd, mode, encoding="utf-8" if mode == "w" else None) as stream:
            yield stream
        if check_abort is not None:
            check_abort()
        commit = os.replace if overwrite else publish
        commit(temporary, target)
    except BaseException:
        try:
            Path(temporary).unlink(missing_ok=True)
        except BaseException:  # noqa: BLE001 — 保留引发回滚的原异常。
            logger.exception("Temporary file cleanup also failed: %s", temporary)
        raise

def write_json(obj, target: Path, *, overwrite=True, check_abort=None) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(target, "w", overwrite=overwrite, check_abort=check_abort) as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return target

import ctypes
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from dexmani_real.utils import logger, require

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1

def publish(src: str | Path, dst: str | Path) -> None:
    src_bytes, dst_bytes = os.fsencode(src), os.fsencode(dst)
    require(b"\x00" not in src_bytes and b"\x00" not in dst_bytes, "embedded null byte")

    # 由内核原子地检查重名并发布，避免并发写入覆盖已有实验。
    renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    if renameat2(_AT_FDCWD, src_bytes, _AT_FDCWD, dst_bytes, _RENAME_NOREPLACE) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno), str(dst))

@contextmanager
def atomic_file(target: Path, mode: str, *, overwrite: bool, check_abort=None):
    # 与目标放在同一目录，确保最终重命名不跨文件系统。
    fd, temp_path = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=target.parent)
    try:
        with os.fdopen(fd, mode, encoding="utf-8" if mode == "w" else None) as stream:
            yield stream

        if check_abort is not None:
            check_abort()

        commit = os.replace if overwrite else publish
        commit(temp_path, target)
    except BaseException:
        try:
            Path(temp_path).unlink(missing_ok=True)
        except BaseException:  # noqa: BLE001 — 保留引发回滚的原异常。
            logger.exception("Temporary file cleanup also failed: %s", temp_path)
        raise

def write_json(obj, target: Path, *, overwrite=True, check_abort=None) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(target, "w", overwrite=overwrite, check_abort=check_abort) as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return target

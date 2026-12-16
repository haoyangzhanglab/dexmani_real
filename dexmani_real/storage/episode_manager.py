"""Raw 目录的占用、发布、丢弃与发现。故障报告独立于示教保存。"""

import logging
import os
import shutil
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from dexmani_real.storage.schema import RawDataError
from dexmani_real.utils.io import publish, write_json

logger = logging.getLogger(__name__)
STAGING_PREFIX = ".tmp_"


def submission_failure_path(episode: Path) -> Path:
    return episode.with_name(f"{episode.name}.submission-failures.json")


def published_raw_path(requested: Path) -> Path:
    resolved = requested.resolve()
    if requested.name.startswith(STAGING_PREFIX) or resolved.name.startswith(STAGING_PREFIX):
        raise RawDataError(f"unpublished Raw: {requested}")
    return resolved


def discover_episode_dirs(input_root: str | Path) -> tuple[Path, ...]:
    """枚举所有 episode 目录，损坏文件由读取边界直接报错。"""
    requested_path = Path(input_root).expanduser()
    if (requested_path / "data.h5").is_file():
        episode = published_raw_path(requested_path)
        return (requested_path.absolute() if requested_path.is_symlink() else episode,)
    root = requested_path.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    episodes = tuple(sorted(p for p in root.iterdir() if p.name.startswith("episode_") and p.is_dir()))
    if not episodes:
        raise FileNotFoundError(f"no episode directories found in {root}")
    return episodes


@dataclass
class EpisodeFiles:
    """一个暂存目录只处置一次。即使丢弃录制，也要保留提交故障。"""

    staging: Path | None = None
    published: Path | None = None
    failure_report: Path | None = None
    report_error: tuple[Path, Exception] | None = None

    def reserve(self, directory: Path, index: int | None) -> Path:
        """以暂存目录占用段名。自动命名允许加后缀，指定编号必须原样使用。"""
        directory.mkdir(parents=True, exist_ok=True)
        name = f"episode_{time.strftime('%Y%m%d_%H%M%S')}" if index is None else f"episode_{index:03d}"
        suffix = 0
        while True:
            episode = f"{name}_{suffix}" if suffix else name
            staging = directory / f"{STAGING_PREFIX}{episode}"
            try:
                staging.mkdir()
            except FileExistsError:
                pass
            else:
                # 拿到段名后再查成品和故障记录，防止并发录制覆盖同名数据。
                destination = directory / episode
                if not os.path.lexists(destination) and not os.path.lexists(submission_failure_path(destination)):
                    self.staging = staging
                    return staging
                staging.rmdir()
            if index is not None:
                raise FileExistsError(f"explicit episode name already exists: {directory / episode}")
            suffix += 1

    @property
    def destination(self) -> Path:
        assert self.staging is not None
        return self.staging.with_name(self.staging.name.removeprefix(STAGING_PREFIX))

    def persist_failures(self, source: str | None, events: Sequence[dict]) -> None:
        if not events or self.failure_report or self.report_error:
            return
        episode = self.destination
        path = submission_failure_path(episode)
        try:
            self.failure_report = write_json(
                {"episode": episode.name, "collection_source": source, "events": events}, path, overwrite=False
            )
        except Exception as exc:
            self.report_error = path, exc
            logger.exception("Could not persist submission failures in %s: %s", path, events)

    def dispose(self, *, save: bool) -> None:
        """只处置已成功关闭的录制。发布中断时按 inode 认领，不能误认同名目标。"""
        staging = self.staging
        assert staging is not None
        source = None
        try:
            if save:
                destination = self.destination
                source = staging.lstat()
                self.published = publish(staging, destination)
            else:
                shutil.rmtree(staging)
            self.staging = None
        except BaseException:
            if source is not None:
                with suppress(OSError):
                    if os.path.samestat(source, destination.lstat()):
                        self.published = destination
            if self.published is not None or not os.path.lexists(staging):
                self.staging = None
            raise

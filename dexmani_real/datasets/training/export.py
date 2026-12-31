import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from dexmani_real.actions import ACTION_SPECS
from dexmani_real.datasets.raw.reader import RawEpisodeReader, discover_episode_dirs
from dexmani_real.datasets.raw.schema import RawDataError, require_raw
from dexmani_real.datasets.training.quality import sample_age_limits, training_rows
from dexmani_real.datasets.training.zarr_store import TrainingZarrWriter, holdout_ids
from dexmani_real.observations.features import ObservationFeatures
from dexmani_real.observations.spec import OBSERVATION_FIELDS, ObservationSpec
from dexmani_real.utils import logger, reject_if, require
from dexmani_real.utils.io import publish, write_json

def select_episodes(source, export):
    episodes = {} if source is None else {path.name: path for path in discover_episode_dirs(source)}
    for name, root in export.sessions.items():
        for path in discover_episode_dirs(root):
            episodes[f"{name}/{path.name}"] = path

    excluded = set()
    if export.include is not None:
        requested = set(export.include)
        if unknown := requested - episodes.keys():
            raise ValueError(f"unknown source ID(s): {sorted(unknown)}")
        excluded = episodes.keys() - requested
        episodes = {name: path for name, path in episodes.items() if name in requested}

    require(episodes, "export has no selected episodes")
    return episodes, excluded

def export_zarr(input_root, output_path, runtime, *, fields, supervision) -> None:
    target = Path(output_path).expanduser().absolute()
    reject_if(os.path.lexists(target), target, FileExistsError)

    export = runtime.export
    selected, excluded = select_episodes(input_root, export)
    held_out_ids = holdout_ids(export.holdout) if export.holdout else set()
    explicit_selection = export.include is not None

    # 按字段定义顺序导出，YAML 中的排列不影响数据清单。
    action_fields = tuple(key for key in ACTION_SPECS if key in fields)
    spec = ObservationSpec(
        tuple(key for key in OBSERVATION_FIELDS if key in fields),
        runtime,
    )
    max_age_s = sample_age_limits(runtime)

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{target.name}.tmp-",
        dir=target.parent,
        ignore_cleanup_errors=True,
    ) as staging:
        writer = TrainingZarrWriter(staging, ObservationFeatures(spec), action_fields)
        decisions = _write_episodes(
            writer, selected,
            excluded=excluded,
            held=held_out_ids,
            supervision=supervision,
            vr_max_age_s=max_age_s["vr"],
            required=explicit_selection,
        )

        rejected = decisions["rejected_episodes"]
        skipped = decisions["skipped_episodes"]
        report = dict(
            decisions,
            supervision=supervision,
            fields=fields,
            accepted_episodes=[row["name"] for row in writer.episodes],
            output=str(target),
            total_frames=writer.total_frames,
            max_sample_age_s=max_age_s,
        )
        if (explicit_selection and rejected) or not writer.episodes:
            failure = target.with_name(f"{target.name}.failed-{uuid4().hex}.json")
            write_json(report, failure, overwrite=False)
            issues = rejected or skipped
            reason = f"{issues[0]['episode']}: {issues[0]['reason']}" if issues else "all sources excluded"
            raise RawDataError(f"未发布 {target}，{reason}，报告 {failure}")

        # 数据和报告只在目录发布时一同可见。
        writer.finish(supervision=supervision, holdout_ids=sorted(held_out_ids))
        write_json(report, Path(staging) / "export_report.json")
        publish(staging, target)

    logger.info(
        "已发布 %s，共 %d 轮、%d 帧，拒绝 %d 轮，跳过 %d 轮",
        target, len(writer.episodes), writer.total_frames, len(rejected), len(skipped),
    )

def _write_episodes(
    writer, selected,
    excluded, held,
    *,
    supervision,
    vr_max_age_s,
    required,
):
    """只登记写完的 episode_id，避免失败的副本挡住后续有效来源。"""
    name_by_id: dict[str, str] = {}
    rejected = []
    skipped = []

    for name, path in selected.items():
        reader = None
        try:
            with RawEpisodeReader(path, tactile=writer.features.spec.tactile_fields.values()) as reader:
                episode_id = reader.episode_id
                if episode_id in held:
                    require_raw(not required, "requested source is in the holdout")
                    excluded.add(name)
                    continue
                if previous := name_by_id.get(episode_id):
                    raise RawDataError(f"duplicate Raw episode identity: {previous} ({selected[previous]})")

                raw_ticks = training_rows(reader, supervision, vr_max_age_s=vr_max_age_s)
                if raw_ticks is None:
                    require_raw(not required, "no_expert_intervention")
                    skipped.append({
                        "episode": name,
                        "episode_id": episode_id,
                        "reason": "no_expert_intervention",
                    })
                    continue

                writer.append(name, reader, raw_ticks)
                name_by_id[episode_id] = name

        except RawDataError as exc:
            stamp_ns = exc.timestamp_ns
            if stamp_ns is None and reader and exc.tick is not None and 0 <= exc.tick < reader.num_ticks:
                stamp_ns = int(reader.ticks["control_ns"][exc.tick])
            rejected.append({
                "episode": name,
                "path": str(path),
                "episode_id": reader.episode_id if reader else None,
                "reason": str(exc),
                "device": exc.device,
                "tick": exc.tick,
                "timestamp_ns": stamp_ns,
            })

    return {
        "rejected_episodes": rejected,
        "skipped_episodes": skipped,
        "excluded_episodes": sorted(excluded),
    }

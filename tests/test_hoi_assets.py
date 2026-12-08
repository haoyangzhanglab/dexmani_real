import os

from dexmani_real.perception.hoi import METRIC_MESH_PATH, tracking_mesh_path
from scripts.cordvip.prepare_task import prepare_tracking_mesh


def test_prepare_rebuilds_from_source_and_tracking_only_needs_prepared_mesh(tmp_path):
    source = tmp_path / "cube" / METRIC_MESH_PATH
    source.parent.mkdir(parents=True)
    mesh = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    source.write_text(mesh)
    prepare_tracking_mesh(source, {})
    target = tracking_mesh_path(tmp_path, "cube")
    stamp = target.stat().st_mtime_ns
    source.write_text(mesh.replace("v 1", "v 2"))
    os.utime(source, ns=(stamp, stamp))
    prepare_tracking_mesh(source, {})
    assert target.read_bytes() == source.read_bytes()

    source.unlink()
    assert tracking_mesh_path(tmp_path, "cube") == target

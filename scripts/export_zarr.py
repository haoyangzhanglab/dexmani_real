"""按连续段导出 Zarr。拒收字段不合要求的 Raw，存储读写失败时终止导出。"""

from dexmani_real.cli import main

if __name__ == "__main__":
    raise SystemExit(main("export_zarr", __doc__))

from dexmani_real.geometry.camera import NATIVE_RGBD, CameraSnapshot

def camera_metadata(camera: CameraSnapshot) -> dict[str, str | float | list[float]]:
    mode = "rgb" if camera.depth is None else NATIVE_RGBD
    values: dict = {"camera_serial": camera.serial, "camera_payload_mode": mode}

    streams = {"color": camera.color}
    if camera.depth is not None:
        streams["depth"] = camera.depth.intrinsics
        values["depth_scale"] = camera.depth.scale_m
        values["camera_T_color_from_depth"] = camera.depth.T_color_from_depth.reshape(-1).tolist()

    for name, intrinsics in streams.items():
        values[f"camera_{name}_width"] = intrinsics.width
        values[f"camera_{name}_height"] = intrinsics.height
        values[f"camera_{name}_intrinsics"] = intrinsics.matrix().reshape(-1).tolist()
        values[f"camera_{name}_distortion_model"] = intrinsics.distortion_model
        values[f"camera_{name}_distortion_coeffs"] = list(intrinsics.distortion_coeffs)

    if camera.T_xarm_base_from_color is not None:
        values["camera_T_xarm_base_from_color"] = camera.T_xarm_base_from_color.reshape(-1).tolist()
    return values

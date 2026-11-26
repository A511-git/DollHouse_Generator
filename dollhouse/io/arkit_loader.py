import json
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from dollhouse.core.types import PosedSession
from dollhouse.geometry.world_converter import CoordinateFrame, WorldConverter


def parse_vec3(val: Union[dict, list, tuple, np.ndarray, None]) -> Optional[List[float]]:
    """Parse a 3D vector from dict ({'x', 'y', 'z'}) or list/tuple [x, y, z]."""
    if val is None:
        return None
    if isinstance(val, dict):
        if "x" in val and "y" in val and "z" in val:
            return [float(val["x"]), float(val["y"]), float(val["z"])]
    elif isinstance(val, (list, tuple, np.ndarray)) and len(val) == 3:
        return [float(val[0]), float(val[1]), float(val[2])]
    return None


def load_arkit_jobdata(
    jobdata_path: Union[str, Path],
    data_dir: Union[str, Path],
    target_world: Union[str, CoordinateFrame] = CoordinateFrame.ARKIT_WORLD,
    anchor_index: int = 0,
) -> List[PosedSession]:
    """
    Parse jobdata.json containing panorama records and match companion <jobId>.jpg and <jobId>.npy.
    
    Extracts direct geometric parameters:
    - magneticHeading: heading in degrees clockwise from North (-Z in ARKit world).
    - arKitData.origin: [X_east, Y_up, Z_south] position in meters.
    - Camera-to-World Pose: R = front_rotation(magneticHeading), t = origin.
    
    Transforms the camera-to-world pose into the requested target_world ('arkit', 'opencv', 'canonical_zup').
    """
    jobdata_path = Path(jobdata_path)
    data_dir = Path(data_dir)

    if not jobdata_path.exists():
        raise FileNotFoundError(f"jobdata.json not found at: {jobdata_path}")
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found at: {data_dir}")

    with open(jobdata_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError(f"Expected a list of capture records in {jobdata_path}, got {type(records)}")

    # Sort records primarily by scanChain.index if available
    records.sort(key=lambda r: r.get("scanChain", {}).get("index", 999999))

    raw_sessions = []

    for i, item in enumerate(records):
        job_id = item.get("jobId")
        if not job_id:
            continue

        # Companion image
        img_candidates = [
            data_dir / f"{job_id}.jpg",
            data_dir / f"{job_id}.jpeg",
            data_dir / f"{job_id}.png",
            data_dir / f"{job_id}_pano.jpg",
        ]
        img_path = next((p for p in img_candidates if p.exists()), None)
        if img_path is None:
            print(f"Warning: No panorama image found for jobId '{job_id}' in {data_dir}. Skipping.")
            continue

        # Companion depth.npy
        depth_candidates = [
            data_dir / f"{job_id}.npy",
            data_dir / f"{job_id}_depth.npy",
            data_dir / job_id / "depth.npy",
        ]
        depth_path = next((p for p in depth_candidates if p.exists()), None)
        if depth_path is None:
            print(f"Warning: No depth.npy found for jobId '{job_id}' in {data_dir}. Skipping.")
            continue

        ak = item.get("arKitData") or {}
        sphere_data = item.get("arkitCapture", {}).get("sphere", {})

        # 1. Resolve Origin in ARKit World [X_east, Y_up, Z_south]
        origin = None
        if ak and ak.get("origin") is not None:
            origin = parse_vec3(ak.get("origin"))
        elif i > 0 and records[i - 1].get("arKitData"):
            prev_ak = records[i - 1]["arKitData"]
            origin = parse_vec3(prev_ak.get("destination"))

        if origin is None:
            origin = parse_vec3(sphere_data.get("origin")) or parse_vec3(item.get("origin"))

        if origin is None or len(origin) != 3:
            print(f"Warning: Invalid origin for jobId '{job_id}'. Skipping.")
            continue

        # 2. Resolve Magnetic Heading (Prioritize root magneticHeading)
        heading = item.get("magneticHeading")
        if heading is None:
            heading = ak.get("originHeading")
            if heading is None:
                heading = sphere_data.get("headingAtPlace", 0.0)

        heading_deg = float(heading)
        pos_arkit = np.array(origin, dtype=np.float32)

        height_above_floor = sphere_data.get("heightAboveFloor")
        scan_chain = item.get("scanChain", {})

        raw_sessions.append({
            "job_id": job_id,
            "image_path": img_path,
            "depth_path": depth_path,
            "origin_arkit": pos_arkit,
            "magnetic_heading_deg": heading_deg,
            "height_above_floor": float(height_above_floor) if height_above_floor is not None else None,
            "scan_chain_index": scan_chain.get("index"),
            "chain_id": scan_chain.get("chainId"),
            "previous_job_id": scan_chain.get("previousSessionId"),
            "next_job_id": scan_chain.get("nextSessionId"),
            "captured_at": ak.get("capturedAt") if ak else None,
            "distance_to_next_meters": float(ak["distanceMeters"]) if ak and ak.get("distanceMeters") is not None else None,
            "horizontal_distance_to_next_meters": float(ak["horizontalDistanceMeters"]) if ak and ak.get("horizontalDistanceMeters") is not None else None,
        })

    if not raw_sessions:
        raise ValueError(f"No valid session pairs matched in {data_dir} from {jobdata_path}")

    if isinstance(target_world, str):
        target_world_enum = CoordinateFrame(target_world) if target_world in [e.value for e in CoordinateFrame] else CoordinateFrame.ARKIT_WORLD
    else:
        target_world_enum = target_world

    result_sessions: List[PosedSession] = []

    for idx, sess in enumerate(raw_sessions):
        h_deg = sess["magnetic_heading_deg"]
        p_arkit = sess["origin_arkit"]

        # Base camera-to-world pose in ARKit world:
        R_arkit = WorldConverter.front_rotation(h_deg)
        t_arkit = p_arkit.copy()

        c2w_arkit = np.eye(4, dtype=np.float32)
        c2w_arkit[:3, :3] = R_arkit
        c2w_arkit[:3, 3] = t_arkit

        # Transform to target world frame if different from ARKit world
        if target_world_enum != CoordinateFrame.ARKIT_WORLD:
            c2w_target = WorldConverter.convert_c2w_pose(
                c2w_arkit,
                from_world=CoordinateFrame.ARKIT_WORLD,
                to_world=target_world_enum,
            )
            R_final = c2w_target[:3, :3]
            t_final = c2w_target[:3, 3]
        else:
            c2w_target = c2w_arkit
            R_final = R_arkit
            t_final = t_arkit

        result_sessions.append(
            PosedSession(
                job_id=sess["job_id"],
                image_path=sess["image_path"],
                depth_path=sess["depth_path"],
                origin_arkit=p_arkit,
                magnetic_heading_deg=h_deg,
                c2w_4x4=c2w_target,
                R=R_final,
                t=t_final,
                world_frame=target_world_enum.value,
                height_above_floor=sess["height_above_floor"],
                scan_chain_index=sess["scan_chain_index"],
                chain_id=sess["chain_id"],
                previous_job_id=sess["previous_job_id"],
                next_job_id=sess["next_job_id"],
                captured_at=sess["captured_at"],
                distance_to_next_meters=sess["distance_to_next_meters"],
                horizontal_distance_to_next_meters=sess["horizontal_distance_to_next_meters"],
                is_anchor=(idx == anchor_index),
            )
        )

    return result_sessions

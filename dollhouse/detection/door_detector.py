from typing import List, Optional, Tuple
import cv2
import numpy as np

from dollhouse.core.types import DetectedDoor
from dollhouse.detection.portal_detector import detect_open_portals, pixel_to_3d_rdf


def merge_nearby_doors(
    raw_doors: List[DetectedDoor],
    min_angular_sep_deg: float = 22.0,
) -> List[DetectedDoor]:
    """Non-maximum suppression: consolidates multiple detections referring to one doorway."""
    if len(raw_doors) <= 1:
        return raw_doors

    sorted_doors = sorted(raw_doors, key=lambda d: (0 if d.door_type == "OPEN_PORTAL" else 1, -d.width_m))
    merged: List[DetectedDoor] = []

    for d in sorted_doors:
        dup = False
        for m in merged:
            diff_deg = abs(d.azimuth_deg - m.azimuth_deg)
            diff_deg = min(diff_deg, 360.0 - diff_deg)
            if diff_deg < min_angular_sep_deg:
                dup = True
                break
        if not dup:
            merged.append(d)

    merged.sort(key=lambda d: d.azimuth_deg)
    for i, d in enumerate(merged, 1):
        d.door_id = i
    return merged


def detect_framed_doors(
    depth_map: np.ndarray,
    rgb_image: Optional[np.ndarray],
    existing_spans: List[Tuple[int, List[int]]],
    station_id: str = "station",
    min_width_m: float = 0.70,
    max_width_m: float = 1.25,
) -> List[DetectedDoor]:
    """
    Pass 2: Detects closed wood doors using vertical Sobel casing and luminance contrast drop.
    """
    if rgb_image is None:
        return []

    H, W = depth_map.shape[:2]
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY) if rgb_image.ndim == 3 else rgb_image
    row_eye = H // 2
    row_lintel = int(H * 0.32)
    row_floor = int(H * 0.78)

    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    vert_profile = np.mean(sobel_x[row_lintel:row_floor, :], axis=0)
    gray_profile = np.median(gray[row_lintel:row_floor, :], axis=0)

    eye_band = depth_map[int(0.42 * H) : int(0.62 * H), :]
    d_prof = np.median(eye_band, axis=0)
    pad_len = 16
    d_pad = np.pad(d_prof, pad_len, mode="wrap")
    d_smooth = np.convolve(d_pad, np.ones(9, dtype=np.float32) / 9.0, mode="same")[pad_len : pad_len + W]

    doors: List[DetectedDoor] = []

    for c in range(0, W, 4):
        covered = False
        for mid, _ in existing_spans:
            dist = abs(c - mid)
            dist = min(dist, W - dist)
            if dist < 50:
                covered = True
                break
        if covered:
            continue

        d_local = float(d_smooth[c])
        if d_local < 0.4 or d_local > 3.0:
            continue

        expected_theta = 0.82 / d_local
        col_span = int((expected_theta / (2.0 * np.pi)) * W)
        if col_span < 16 or col_span > 200:
            continue

        c_left = (c - col_span // 2) % W
        c_right = (c + col_span // 2) % W
        c_left_wall = (c_left - 20) % W
        c_right_wall = (c_right + 20) % W

        panel_luminance = (
            float(np.median(gray_profile[min(c_left, c_right) : max(c_left, c_right) + 1]))
            if c_right > c_left
            else float(gray_profile[c])
        )
        wall_luminance = float((gray_profile[c_left_wall] + gray_profile[c_right_wall]) / 2.0)
        contrast_drop = wall_luminance - panel_luminance
        casing_edge = float(vert_profile[c_left] + vert_profile[c_right])

        if contrast_drop >= 45.0 and casing_edge >= 20.0:
            theta = (col_span / W) * 2.0 * np.pi
            w_metric = float(2.0 * d_local * np.sin(theta / 2.0))

            if min_width_m <= w_metric <= max_width_m:
                p_mid = pixel_to_3d_rdf(c, row_eye, d_local, W, H)
                existing_spans.append((c, [int(c_left), int(c_right)]))
                doors.append(
                    DetectedDoor(
                        station_id=station_id,
                        door_id=len(doors) + 1,
                        door_name=f"Wood Door Panel ({c / W * 360.0:.0f}°)",
                        door_type="FRAMED_WOOD_DOOR",
                        col_range=[int(c_left), int(c_right)],
                        center_col=int(c),
                        azimuth_deg=round(c / W * 360.0, 1),
                        width_m=round(w_metric, 2),
                        height_m=2.05,
                        center_3d=[round(float(k), 2) for k in p_mid],
                        foreground_depth_m=round(d_local, 2),
                        background_depth_m=None,
                        has_lintel=True,
                    )
                )

    return doors


def detect_all_doors_in_station(
    depth_map: np.ndarray,
    rgb_image: Optional[np.ndarray] = None,
    station_id: str = "station",
) -> List[DetectedDoor]:
    """Combines Pass 1 (Portals) and Pass 2 (Framed Doors) with angular NMS."""
    portals, spans = detect_open_portals(depth_map, station_id=station_id)
    wood_doors = detect_framed_doors(depth_map, rgb_image, spans, station_id=station_id)
    all_raw = portals + wood_doors
    return merge_nearby_doors(all_raw, min_angular_sep_deg=22.0)

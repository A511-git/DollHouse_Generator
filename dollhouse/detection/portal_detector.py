from typing import List, Tuple
import numpy as np

from dollhouse.core.types import DetectedDoor


def pixel_to_3d_rdf(x: float, y: float, depth: float, W: int, H: int) -> np.ndarray:
    """Unproject (x, y, depth) into 3D OpenCV RDF camera coordinates."""
    lat = (y / H - 0.5) * np.pi
    lon = (x / W - 0.5) * (2.0 * np.pi)
    dx = np.cos(lat) * np.sin(lon)
    dy = np.sin(lat)
    dz = np.cos(lat) * np.cos(lon)
    return np.array([dx, dy, dz], dtype=np.float32) * depth


def detect_open_portals(
    depth_map: np.ndarray,
    station_id: str = "station",
    min_jump_m: float = 0.85,
    min_width_m: float = 0.68,
    max_width_m: float = 2.40,
) -> Tuple[List[DetectedDoor], List[Tuple[int, List[int]]]]:
    """
    Pass 1: Detects open portals and archways via radial depth step discontinuities.
    """
    H, W = depth_map.shape[:2]
    row_eye = H // 2
    row_lintel = int(H * 0.32)

    eye_band = depth_map[int(0.42 * H) : int(0.62 * H), :]
    d_prof = np.median(eye_band, axis=0)

    pad_len = 16
    d_pad = np.pad(d_prof, pad_len, mode="wrap")
    d_smooth = np.convolve(d_pad, np.ones(9, dtype=np.float32) / 9.0, mode="same")[pad_len : pad_len + W]

    win_size = int(W * 0.08)
    d_pad_win = np.pad(d_smooth, win_size, mode="wrap")
    local_fg = np.zeros(W, dtype=np.float32)
    for i in range(W):
        local_fg[i] = np.min(d_pad_win[i : i + 2 * win_size + 1])

    depth_jump = d_smooth - local_fg
    is_open = (depth_jump > min_jump_m) & (d_smooth > 2.2)

    is_open_2x = np.tile(is_open, 2)
    diff = np.diff(is_open_2x.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    found_spans = []
    portals: List[DetectedDoor] = []

    if len(starts) > 0 and len(ends) > 0:
        for s in starts:
            matching_ends = ends[ends > s]
            if len(matching_ends) == 0:
                continue
            e = matching_ends[0]
            seg_len = e - s
            if 15 <= seg_len <= (W * 0.22):
                mid = (s + e) // 2 % W
                c_start = s % W
                c_end = e % W

                dup = False
                for prev_mid, _ in found_spans:
                    dist = abs(mid - prev_mid)
                    dist = min(dist, W - dist)
                    if dist < 45:
                        dup = True
                        break
                if dup:
                    continue

                d_fg = min(d_smooth[(c_start - 10) % W], d_smooth[(c_end + 10) % W])
                theta_span = (seg_len / W) * 2.0 * np.pi
                w_metric = float(2.0 * d_fg * np.sin(theta_span / 2.0))

                if min_width_m <= w_metric <= max_width_m:
                    d_peak = float(np.max(d_smooth[c_start : c_end if c_end > c_start else c_end + W]))
                    lintel_d = np.median(depth_map[row_lintel : row_lintel + 40, max(0, mid - 15) : min(W, mid + 15)])
                    has_lintel = bool(lintel_d < (d_peak - 0.5))

                    p_mid = pixel_to_3d_rdf(mid, row_eye, d_fg, W, H)
                    found_spans.append((mid, [int(c_start), int(c_end)]))
                    portals.append(
                        DetectedDoor(
                            station_id=station_id,
                            door_id=len(portals) + 1,
                            door_name=f"Open Portal ({mid / W * 360.0:.0f}°)",
                            door_type="OPEN_PORTAL",
                            col_range=[int(c_start), int(c_end)],
                            center_col=int(mid),
                            azimuth_deg=round(mid / W * 360.0, 1),
                            width_m=round(w_metric, 2),
                            height_m=2.10,
                            center_3d=[round(float(c), 2) for c in p_mid],
                            foreground_depth_m=round(float(d_fg), 2),
                            background_depth_m=round(float(d_peak), 2),
                            has_lintel=has_lintel,
                        )
                    )

    return portals, found_spans

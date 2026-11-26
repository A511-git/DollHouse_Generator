"""Pure-code architectural door and portal detection engine."""
from dollhouse.detection.portal_detector import detect_open_portals
from dollhouse.detection.door_detector import detect_framed_doors, detect_all_doors_in_station

__all__ = [
    "detect_open_portals",
    "detect_framed_doors",
    "detect_all_doors_in_station",
]

"""Keypoint channels the estimator predicts, one heatmap per (class, keypoint).

Names follow the labels.json schema of the engine label generator (task 10) and the public sample
Krishnan231/reality-check-perception-sample. Part classes are the whole kit, including clutter sizes,
because hidden tasks may use any kit part.
"""

from __future__ import annotations

BOLT_KPS = ("head", "under_head", "tip", "centre")
NUT_KPS = ("centre", "face_a", "face_b", "flat")
WASHER_KPS = ("centre", "face_a", "face_b")

PART_CLASSES: dict[str, tuple[str, ...]] = {
    "bolt_m16x50": BOLT_KPS, "bolt_m24x70": BOLT_KPS, "bolt_m30x100": BOLT_KPS,
    "nut_m12": NUT_KPS, "nut_m16": NUT_KPS, "nut_m20": NUT_KPS,
    "nut_m24": NUT_KPS, "nut_m30": NUT_KPS, "nut_m36": NUT_KPS,
    "washer_m12": WASHER_KPS, "washer_m16": WASHER_KPS, "washer_m20": WASHER_KPS, "washer_m33": WASHER_KPS,
}

FIXTURE_KPS = (
    "block_top0", "block_top1", "block_top2", "block_top3",
    "tray_top0", "tray_top1", "tray_top2", "tray_top3",
    "seat_tray", "seat_bore_m16", "seat_bore_m24", "seat_bore_m30",
    "seat_hex_m24", "seat_hex_m30", "seat_hex_m36",
)

# Robot keypoints for per-episode side-camera calibration (FK gives their 3D positions exactly).
# Present only in labels that carry "robot_keypoints3d" (task 10 v1); missing ones are masked out.
ROBOT_KPS = (
    "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
    "gripperframe", "left_pad", "right_pad",
)


def channels() -> list[tuple[str, str]]:
    """Ordered (group, keypoint) pairs; group is 'fixture', 'robot' or a part class."""
    out = [("fixture", k) for k in FIXTURE_KPS]
    out += [("robot", k) for k in ROBOT_KPS]
    for cls, kps in PART_CLASSES.items():
        out += [(cls, k) for k in kps]
    return out


CHANNELS = channels()
INDEX = {c: i for i, c in enumerate(CHANNELS)}
NUM_CHANNELS = len(CHANNELS)

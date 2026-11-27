"""Write `src/fastforks/calibration/aruco_dictionaries.npz`: the marker bits of OpenCV's predefined dictionaries.

    uv run python tools/make_aruco_dictionaries.py

One entry per base dictionary (`4x4_1000` ... `7x7_1000`, `aruco_original`, the AprilTag families,
`aruco_mip_36h12`): `[n, side, side]` bits (1 = white), rotation 0, packed with `np.packbits`. OpenCV's
`DICT_4X4_50` / `_100` / `_250` are the first 50 / 100 / 250 markers of `DICT_4X4_1000` (checked here). The bits
come from OpenCV's `predefined_dictionaries.hpp` (Apache-2.0; ArUco BSD, AprilTag BSD-2-Clause, see
THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src/fastforks/calibration/aruco_dictionaries.npz"
BASES = {
    "4x4_1000": "DICT_4X4_1000",
    "5x5_1000": "DICT_5X5_1000",
    "6x6_1000": "DICT_6X6_1000",
    "7x7_1000": "DICT_7X7_1000",
    "aruco_original": "DICT_ARUCO_ORIGINAL",
    "apriltag_16h5": "DICT_APRILTAG_16h5",
    "apriltag_25h9": "DICT_APRILTAG_25h9",
    "apriltag_36h10": "DICT_APRILTAG_36h10",
    "apriltag_36h11": "DICT_APRILTAG_36h11",
    "aruco_mip_36h12": "DICT_ARUCO_MIP_36h12",
}


def bits(name: str) -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    return np.stack(
        [
            cv2.aruco.Dictionary_getBitsFromByteList(d.bytesList[i : i + 1], d.markerSize)
            for i in range(d.bytesList.shape[0])
        ]
    ).astype(np.uint8)


def main() -> None:
    out = {}
    for key, name in BASES.items():
        b = bits(name)
        if key.endswith("_1000"):
            for n in (50, 100, 250):
                assert np.array_equal(bits(name.replace("1000", str(n))), b[:n]), name  # noqa: S101 - a dev check
        out[key] = np.packbits(b.reshape(len(b), -1), axis=1)
        out[key + "_side"] = np.array(b.shape[1])
    np.savez_compressed(OUT, **out)
    print(f"{OUT}: {', '.join(f'{k} {len(v)}' for k, v in out.items() if not k.endswith('_side'))}")


if __name__ == "__main__":
    main()

"""Compares cell-01 and cell-03 shots taken with the per-cell camera aim.

usage: aimcheck.py <cell-01 repo> <cell-03 repo> <rails>
Prints top/front offsets per rail and writes state/aimcheck.jpg (rail 0.7; left cell-01,
right cell-03; top row top camera, bottom row front camera).
"""
import subprocess, sys
import cv2
from align import load, diff, HERE
from camera_match import offset

rails = [float(x) for x in sys.argv[3].split()]
a, b = load(sys.argv[1], rails), load(sys.argv[2], rails)
for r in rails:
    for c in ("top", "front"):
        try:
            dx, dy, s, rot, n = offset(a[r][c], b[r][c])
            m = f"dx={dx:+.1f} dy={dy:+.1f} scale={s:.3f} rot={rot:+.1f} matches={n}"
        except Exception as exc:
            m = f"no match ({exc})"
        print(f"rail {r:.2f} {c}: {m}; diff {diff(a[r][c], b[r][c]):.1f}; brightness {cv2.imread(a[r][c], 0).mean():.0f}/{cv2.imread(b[r][c], 0).mean():.0f}")
    print(f"rail {r:.2f} start joints cell-01 minus cell-03: " + " ".join(f"{v:+.1f}" for v in a[r]["state0"] - b[r]["state0"]))
r = 0.7 if 0.7 in rails else rails[0]
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a[r]["top"], "-i", b[r]["top"], "-i", a[r]["front"], "-i", b[r]["front"],
                "-filter_complex", "[0][1]hstack[x];[2][3]hstack[y];[x][y]vstack", str(HERE / "state" / "aimcheck.jpg")], check=True)

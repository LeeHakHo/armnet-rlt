"""Picks the collect2027 camera and rail settings from the alignment shots.

usage: align.py <cell-01 repo> <cell-03 repo> <cell-01 rails> <cell-03 rails>

Compares the first frame of each episode (top, front) and the start joint state.
Camera: cell-01 and cell-03 at rail 0.7 with each cell's calibrated aim; the views
match when top and front are within MAX_PX pixels and MAX_ROT degrees (426x240).
Otherwise align.env keeps the old per-cell aim. Rail: the cell-01 rail whose top frame
(brightness-normalised) differs least from cell-03 at 0.7; cell-01's ID range moves by
that rail minus 0.7, only when the candidates differ by at least MIN_SPREAD. Writes state/align.env and state/align.txt.
"""
import glob, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from huggingface_hub import snapshot_download
sys.path.insert(0, "/scr/hyeonhoo/code/armnet-rlt/tools")
from camera_match import offset

HERE = Path(__file__).parent
FRAMES = HERE / "state" / "frames"; FRAMES.mkdir(parents=True, exist_ok=True)
MAX_PX, MAX_ROT, REF, MIN_SPREAD = 8.0, 2.0, 0.7, 3.0
OLD_AIM = "cell-03=top.tilt=0.1661;cell-01=top.pan=0.405,top.tilt=0.175"


def load(repo, rails):
    root = snapshot_download(repo, repo_type="dataset", allow_patterns=["meta/**", "videos/**", "data/**"])
    meta = pd.concat(pd.read_parquet(p) for p in glob.glob(root + "/meta/episodes/*/*.parquet")).sort_values("episode_index")
    data = pd.concat(pd.read_parquet(p) for p in glob.glob(root + "/data/*/*.parquet"))
    out = {}
    for (_, row), rail in zip(meta.iterrows(), rails):
        e = int(row["episode_index"])
        st = data[data.episode_index == e].sort_values("frame_index")
        d = {"state0": np.array(st["observation.state"].iloc[0])}
        for c in ("top", "front", "wrist"):
            key = f"videos/observation.images.{c}"
            src = f"{root}/{key}/chunk-{int(row[key + '/chunk_index']):03d}/file-{int(row[key + '/file_index']):03d}.mp4"
            img = FRAMES / f"{repo.split('/')[-1]}_{rail}_{c}.jpg"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(float(row[key + "/from_timestamp"]) + 0.05), "-i", src,
                            "-frames:v", "1", "-vf", "scale=426:240", str(img)], check=True)
            d[c] = str(img)
        out[rail] = d
    return out


def diff(a, b):
    """Mean absolute grey-level difference after matching mean brightness."""
    x = cv2.GaussianBlur(cv2.imread(a, 0).astype(float), (5, 5), 0)
    y = cv2.GaussianBlur(cv2.imread(b, 0).astype(float), (5, 5), 0)
    return float(np.abs(x * (y.mean() / x.mean()) - y).mean())


def main():
    r01, r03 = [float(x) for x in sys.argv[3].split()], [float(x) for x in sys.argv[4].split()]
    c01, c03 = load(sys.argv[1], r01), load(sys.argv[2], r03)
    rep = []
    a, b = c01[REF], c03[REF]
    cam_ok = True
    for c in ("top", "front"):
        try:
            dx, dy, s, rot, n = offset(a[c], b[c])
            ok = abs(dx) <= MAX_PX and abs(dy) <= MAX_PX and abs(rot) <= MAX_ROT
            rep.append(f"{c} at rail {REF}: dx={dx:+.1f} dy={dy:+.1f} scale={s:.3f} rot={rot:+.1f} matches={n} -> {'ok' if ok else 'off'}")
        except Exception as exc:
            ok = False; rep.append(f"{c} at rail {REF}: no match ({exc})")
        cam_ok &= ok
        ga, gb = cv2.imread(a[c], 0).mean(), cv2.imread(b[c], 0).mean()
        rep.append(f"{c} brightness cell-01 {ga:.0f} / cell-03 {gb:.0f}")
    rep.append("start joints cell-01 minus cell-03 at rail %.2f: %s" % (REF, " ".join(f"{v:+.1f}" for v in a["state0"] - b["state0"])))
    scores = {r: diff(c01[r]["top"], b["top"]) for r in r01}
    for r in r01:
        rep.append(f"cell-01 rail {r:.2f} vs cell-03 rail {REF}: top diff {scores[r]:.2f}")
    for r in r03:
        if r != REF:
            rep.append(f"cell-03 rail {r:.2f} vs cell-03 rail {REF}: top diff {diff(c03[r]['top'], b['top']):.2f}")
    best = min(scores, key=scores.get)
    spread = max(scores.values()) - min(scores.values())
    shift = round(best - REF, 3) if spread >= MIN_SPREAD else 0.0
    env = []
    if not cam_ok:
        env.append(f'export RLT_CELL_CAMERA_AIM="{OLD_AIM}"')
    if shift:
        lo, hi = round(0.65 + shift, 3), round(0.75 + shift, 3)
        env.append(f'export RLT_CELL_RAIL="cell-01={lo},{hi}"')
    rep.append(f"camera: {'calibrated aim on both cells' if cam_ok else 'views differ; old per-cell aim ' + OLD_AIM}")
    rep.append(f"rail: cell-01 closest to cell-03 {REF} at {best:.2f} (spread {spread:.1f}); " + (f"cell-01 ID range {lo}-{hi}" if shift else "same range on both cells (0.65-0.75)"))
    (HERE / "state" / "align.env").write_text("\n".join(env) + "\n")
    (HERE / "state" / "align.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()

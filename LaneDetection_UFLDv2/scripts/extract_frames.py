"""Muestrea N frames distribuidos uniformemente de un video y los guarda como PNG,
para armar el set de frames candidatos a anotar manualmente.

Uso:
    python extract_frames.py --video ../test_videos/pista_uaslp_01.mp4 --out ../dataset/images --n 100
"""
import argparse
import os

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--prefix", default="frame")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, args.n, dtype=int)

    written = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        name = f"{args.prefix}_{idx:06d}.png"
        cv2.imwrite(os.path.join(args.out, name), frame)
        written += 1
    cap.release()
    print(f"total frames en video: {total}")
    print(f"frames escritos: {written} -> {args.out}")


if __name__ == "__main__":
    main()

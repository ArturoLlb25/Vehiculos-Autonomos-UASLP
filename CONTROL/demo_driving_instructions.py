"""
demo_driving_instructions.py
=============================
Demo integrado: modulo 1 (deteccion de carril, UFLD v2 fine-tuneado) + modulo 2
(PID) sobre el mismo video, mostrando en pantalla la instruccion de manejo
resultante (SIGUE RECTO / GIRA IZQUIERDA / GIRA DERECHA) ademas del carril
detectado (banda verde) y las metricas crudas (error lateral, heading).

Uso:
    python demo_driving_instructions.py ^
        --config ../LaneDetection_UFLDv2/Ultra-Fast-Lane-Detection-v2/configs/culane_res18.py ^
        --weights ../LaneDetection_UFLDv2/weights/culane_res18_uaslp_finetuned.pth ^
        --video ../LaneDetection_UFLDv2/test_videos/pista_uaslp_01.mp4 ^
        --output ../LaneDetection_UFLDv2/outputs/demo_reunion.mp4 ^
        --lane-width-m 0.135
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

LANEDET_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "LaneDetection_UFLDv2", "scripts"))
sys.path.insert(0, LANEDET_SCRIPTS)
sys.path.insert(0, os.path.dirname(__file__))

import ufldv2_compat  # noqa: E402
from ufldv2_compat import build_cfg, build_model, load_weights as _load_weights  # noqa: E402
from extract_lane_error import (  # noqa: E402
    pred2coords_by_lane, compute_lane_signal, WidthCalibrator,
    build_lane_band_polygon, EMA,
)
from pid_controller import LaneData, PIDController  # noqa: E402


OMEGA_STRAIGHT_THRESHOLD = 0.15  # rad/s -- por debajo de esto se considera "sigue recto"


def instruction_from_omega(omega):
    if omega > OMEGA_STRAIGHT_THRESHOLD:
        return "GIRA IZQUIERDA", (0, 165, 255)
    elif omega < -OMEGA_STRAIGHT_THRESHOLD:
        return "GIRA DERECHA", (0, 165, 255)
    else:
        return "SIGUE RECTO", (0, 220, 0)


def draw_instruction_panel(vis, instruction, color, signal):
    h, w = vis.shape[:2]
    panel_h = 70
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (0, 0, 0), -1)
    vis = cv2.addWeighted(overlay, 0.6, vis, 0.4, 0)

    cv2.putText(vis, instruction, (20, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)

    detail = "sin deteccion"
    if signal["lateral_error_m"] is not None:
        detail = f"err: {signal['lateral_error_m']*100:+.1f}cm  heading: {signal['heading_deg']:+.1f}deg  ({signal['signal_source']})"
    cv2.putText(vis, detail, (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--lane-width-m", type=float, default=0.135)
    p.add_argument("--camera-center-offset-px", type=int, default=0)
    p.add_argument("--kp-lateral", type=float, default=0.05)
    p.add_argument("--kp-angle", type=float, default=1.0)
    p.add_argument("--ki", type=float, default=0.002)
    p.add_argument("--kd", type=float, default=0.0)
    p.add_argument("--v-max", type=float, default=25.0)
    p.add_argument("--max-turn-rate", type=float, default=1.5)
    p.add_argument("--smooth-alpha", type=float, default=0.3, help="suavizado EMA para que la instruccion no titile")
    p.add_argument("--max-frames", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device: {device}")
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    cfg = build_cfg(args.config)
    net = build_model(cfg, device)
    net = _load_weights(net, args.weights, device, strict=False)
    net.eval()

    img_transforms = transforms.Compose([
        transforms.Resize((int(cfg.train_height / cfg.crop_ratio), cfg.train_width)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    crop_size = cfg.train_height

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"no se pudo abrir: {args.video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] fuente: {args.video}  {frame_w}x{frame_h} @ {fps_in:.1f}fps")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    vout = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (frame_w, frame_h))

    calibrator = WidthCalibrator()
    err_ema = EMA(args.smooth_alpha)
    head_ema = EMA(args.smooth_alpha)
    dt = 1.0 / fps_in
    controller = PIDController(args.kp_lateral, args.kp_angle, args.ki, args.kd, args.v_max, dt,
                                max_turn_rate_rad=args.max_turn_rate)

    frame_idx = 0
    t0 = time.time()
    with torch.no_grad():
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break

            img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            x = img_transforms(Image.fromarray(img_rgb))
            x = x[:, -crop_size:, :].unsqueeze(0).to(device)

            pred = net(x)
            coords = pred2coords_by_lane(pred, cfg.row_anchor, cfg.col_anchor,
                                          original_image_width=frame_w, original_image_height=frame_h)
            signal = compute_lane_signal(coords, frame_w, args.camera_center_offset_px,
                                          args.lane_width_m, calibrator=calibrator)

            err_smooth = err_ema.update(signal["lateral_error_m"] * 100.0 if signal["lateral_error_m"] is not None else None)
            head_smooth = head_ema.update(signal["heading_deg"])
            detected = err_smooth is not None and head_smooth is not None

            lane_data = LaneData(err_smooth if detected else 0.0, head_smooth if detected else 0.0,
                                  lane_detected=detected)
            _, omega = controller.calculate_commands(lane_data)
            instruction, color = instruction_from_omega(omega if detected else 0.0)
            if not detected:
                instruction, color = "SIN CARRIL", (0, 0, 255)

            vis = frame_bgr.copy()
            band = build_lane_band_polygon(coords.get(1, []), coords.get(2, []))
            if band is not None:
                overlay = vis.copy()
                cv2.fillPoly(overlay, [band], (0, 200, 0))
                vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
            colors = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 255, 255), 3: (255, 0, 255)}
            for lane_idx, pts in coords.items():
                for pt in pts:
                    cv2.circle(vis, pt, 4, colors[lane_idx], -1)

            vis = draw_instruction_panel(vis, instruction, color, signal)
            vout.write(vis)

            frame_idx += 1
            if frame_idx % 100 == 0:
                elapsed = time.time() - t0
                print(f"[INFO] frame {frame_idx}  ({frame_idx/elapsed:.1f} fps)")

    cap.release()
    vout.release()
    elapsed = time.time() - t0
    print(f"[INFO] listo: {frame_idx} frames en {elapsed:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()

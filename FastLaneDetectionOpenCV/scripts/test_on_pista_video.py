"""
test_on_pista_video.py
========================
Corre el pipeline clasico de OpenCV (deteccion por color/umbral + sliding
window + perspectiva de pajaro, ya existente en detection/ y analysis/) sobre
un video arbitrario (en vez de camara en vivo, como hace test_detection.py),
para comparar resultados contra el modulo 1 (UFLD v2 fine-tuneado).

Ajustes hechos SOLO en este script (no se toco el resto del pipeline):
  - Se desactiva la correccion de distorsion de camara_matrix.pkl/dist_coeffs.pkl:
    esa calibracion se hizo a una resolucion distinta (640x480, config original
    para DroidCam) a la de nuestro video (848x478) -- aplicarla igual
    corromperia la geometria en vez de corregirla.
  - Se recalibra pixeles->cm usando el ancho REAL medido de la pista (13.5cm,
    ver docs/module1-lane-detection.md) en vez de la heuristica generica
    TAPE_WIDTH_CM*8 (~14.8cm) que trae LaneAnalyzer.auto_calibrate_scale.
  - ImageProcessor.detect_black_lanes() umbraliza brillo (V<75) asumiendo cinta
    NEGRA sobre piso claro (supuesto original de config/detection_config.py,
    de antes de que se construyera la pista real). La pista real es cinta AZUL
    MARINO sobre cartoncillo blanco -- el umbral de brillo confunde el piso de
    madera (oscuro) con la cinta y el detector fallaba casi siempre (0.3% de
    frames). Se parchea aqui (sin tocar el archivo original) para segmentar por
    COLOR (tono azul en HSV) en vez de brillo -- ver debug_blue_mask() abajo,
    validado visualmente en _debug_threshold.py antes de aplicarlo.

Uso:
    python test_on_pista_video.py --video ../../LaneDetection_UFLDv2/test_videos/pista_uaslp_01.mp4
"""
import argparse
import csv
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from detection.lane_detector import LaneDetector
from analysis.geometry import evaluate_poly

REAL_LANE_WIDTH_CM = 13.5


def disable_mismatched_calibration(detector):
    """La calibracion guardada es de otra camara/resolucion -- forzar
    undistort_image a devolver la imagen sin tocar (mismo fallback que usa el
    codigo cuando no hay calibracion cargada)."""
    detector.calibrator.camera_matrix = None
    detector.calibrator.dist_coeffs = None


def use_blue_tape_mask(detector):
    """Reemplaza el umbral de brillo (negro) por un umbral de color (azul),
    ajustado a la cinta real de la pista (H~95-135, S>80 en HSV de OpenCV).
    Ver _debug_threshold.py para la muestra de pixeles que valido este rango."""
    processor = detector.processor

    def patched_detect(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower = np.array([95, 80, 40])
        upper = np.array([135, 255, 255])
        return cv2.inRange(hsv, lower, upper)

    processor.detect_black_lanes = types.MethodType(patched_detect, processor)


def use_wide_roi(detector):
    """El ROI generico por defecto (trapecio bottom-60%, ancho 10-90%) fue
    disenado para una vista de dashcam normal -- en nuestro video, muy cerca y
    en angulo picado, seguido corta la linea derecha o izquierda por completo.
    Se ensancha a casi todo el frame como mejor esfuerzo (no elimina el
    problema de fondo: muchos frames de este video solo muestran una linea,
    sin importar el ROI -- ver docs de comparacion)."""
    processor = detector.processor

    def wide_roi(self, image_shape):
        h, w = image_shape[:2]
        return np.array([
            [int(w * 0.02), h], [int(w * 0.02), int(h * 0.15)],
            [int(w * 0.98), int(h * 0.15)], [int(w * 0.98), h],
        ], dtype=np.int32)

    processor.get_default_roi = types.MethodType(wide_roi, processor)


def use_real_lane_width(detector, real_width_cm):
    """Reemplaza la heuristica TAPE_WIDTH_CM*8 por el ancho real medido de la
    pista, calibrando con el primer ancho de carril detectado en pixeles."""
    analyzer = detector.analyzer

    def patched_auto_calibrate(self, image_width, image_height, left_fit, right_fit):
        y_eval = image_height - 1
        left_x = evaluate_poly(left_fit, y_eval)
        right_x = evaluate_poly(right_fit, y_eval)
        lane_width_pixels = right_x - left_x
        self.calibrate_scale(image_width, image_height, lane_width_pixels, real_width_cm)

    analyzer.auto_calibrate_scale = types.MethodType(patched_auto_calibrate, analyzer)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--output", default=None, help="video anotado de salida")
    p.add_argument("--csv", default=None, help="CSV con la senal por frame")
    p.add_argument("--max-frames", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    detector = LaneDetector()
    disable_mismatched_calibration(detector)
    use_blue_tape_mask(detector)
    use_wide_roi(detector)
    use_real_lane_width(detector, REAL_LANE_WIDTH_CM)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"no se pudo abrir: {args.video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] fuente: {args.video}  {frame_w}x{frame_h} @ {fps_in:.1f}fps")

    vout = None
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
        vout = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (frame_w, frame_h))

    csv_writer = None
    csv_file = None
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)) or ".", exist_ok=True)
        csv_file = open(args.csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame_idx", "t_s", "detected", "lateral_error_cm", "heading_angle_deg",
            "lane_width_cm", "confidence",
        ])

    frame_idx = 0
    n_detected = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames is not None and frame_idx >= args.max_frames:
            break

        result = detector.process_frame(frame, visualize=True)

        if result["detected"]:
            n_detected += 1
            ld = result["lane_data"]
            if csv_writer is not None:
                csv_writer.writerow([
                    frame_idx, f"{frame_idx / fps_in:.3f}", True,
                    ld.lateral_error_cm, ld.heading_angle_deg, ld.lane_width_cm, ld.confidence,
                ])
            vis = result["visualization"]
        else:
            if csv_writer is not None:
                csv_writer.writerow([frame_idx, f"{frame_idx / fps_in:.3f}", False, "", "", "", ""])
            vis = frame.copy()
            cv2.putText(vis, "NO DETECTION", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        if vout is not None:
            vout.write(vis)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"[INFO] frame {frame_idx}")

    cap.release()
    if vout is not None:
        vout.release()
    if csv_file is not None:
        csv_file.close()

    print(f"[INFO] listo: {frame_idx} frames, detectados: {n_detected} ({100*n_detected/max(frame_idx,1):.1f}%)")


if __name__ == "__main__":
    main()

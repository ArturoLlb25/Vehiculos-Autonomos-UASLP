"""
extract_lane_error.py
======================
Modulo 1 - Vehiculo Autonomo UASLP

Corre UFLD v2 (Ultra-Fast-Lane-Detection-v2) sobre un video arbitrario (no requiere
la estructura de dataset de CULane/Tusimple, a diferencia de demo.py del repo
original) y extrae, por cada frame:

  - error lateral en pixeles (y en metros si se calibra --lane-width-m)
  - angulo de heading del carril (grados) respecto al eje vertical de la camara

Estas dos senales son las entradas del controlador PID / Pure Pursuit del modulo 2.

Uso tipico:
    python extract_lane_error.py ^
        --config ../Ultra-Fast-Lane-Detection-v2/configs/culane_res18.py ^
        --weights ../weights/culane_res18.pth ^
        --video ../test_videos/pista_uaslp_01.mp4 ^
        --output ../outputs/pista_uaslp_01_annotated.mp4 ^
        --csv ../outputs/pista_uaslp_01_lane_signal.csv ^
        --lane-width-m 0.40 ^
        --show

Para la transmision del celular por WiFi (ej. app "IP Webcam" en Android), --video
acepta una URL http/rtsp directamente, por ejemplo:
    --video http://192.168.1.50:8080/video

Convencion de signos (documentada tambien en docs/module1-lane-detection.md):
  - lateral_error_px/m > 0  => el centro del carril detectado esta a la DERECHA
    del centro de la imagen => el vehiculo esta desviado hacia la IZQUIERDA.
  - heading_deg > 0 => el carril, visto de lejos hacia cerca, se inclina hacia
    la DERECHA (el vehiculo deberia girar a la derecha para alinearse).
  Verificar empiricamente con la camara ya montada en el chasis antes de usar
  estas senales en el controlador; el offset de montaje de la camara se ajusta
  con --camera-center-offset-px.
"""
import argparse
import csv
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

import ufldv2_compat  # noqa: E402  (setup() se corre al importar; ver ese archivo)
from ufldv2_compat import build_cfg, build_model, load_weights as _load_weights  # noqa: E402


def load_weights(net, weights_path, device):
    net = _load_weights(net, weights_path, device, strict=False)
    net.eval()
    return net


def pred2coords_by_lane(pred, row_anchor, col_anchor, local_width=1,
                         original_image_width=1640, original_image_height=590):
    """Version adaptada de demo.pred2coords() del repo original, pero devuelve
    SIEMPRE un dict {0: [...], 1: [...], 2: [...], 3: [...]} (lista vacia si el
    carril no fue detectado) en vez de una lista de longitud variable, para poder
    indexar de forma confiable el carril ego-izquierdo (1) y ego-derecho (2)
    tal como los define la convencion de CULane (4 marcas de carril: extrema
    izq, ego-izq, ego-der, extrema der)."""
    batch_size, num_grid_row, num_cls_row, num_lane_row = pred["loc_row"].shape
    batch_size, num_grid_col, num_cls_col, num_lane_col = pred["loc_col"].shape

    max_indices_row = pred["loc_row"].argmax(1).cpu()
    valid_row = pred["exist_row"].argmax(1).cpu()
    max_indices_col = pred["loc_col"].argmax(1).cpu()
    valid_col = pred["exist_col"].argmax(1).cpu()

    loc_row = pred["loc_row"].cpu()
    loc_col = pred["loc_col"].cpu()

    coords = {0: [], 1: [], 2: [], 3: []}
    row_lane_idx = [1, 2]
    col_lane_idx = [0, 3]

    for i in row_lane_idx:
        if valid_row[0, :, i].sum() > num_cls_row / 2:
            tmp = []
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    lo = max(0, max_indices_row[0, k, i] - local_width)
                    hi = min(num_grid_row - 1, max_indices_row[0, k, i] + local_width) + 1
                    all_ind = torch.tensor(list(range(lo, hi)))
                    out_tmp = (loc_row[0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_row - 1) * original_image_width
                    tmp.append((int(out_tmp), int(row_anchor[k] * original_image_height)))
            coords[i] = tmp

    for i in col_lane_idx:
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            tmp = []
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    lo = max(0, max_indices_col[0, k, i] - local_width)
                    hi = min(num_grid_col - 1, max_indices_col[0, k, i] + local_width) + 1
                    all_ind = torch.tensor(list(range(lo, hi)))
                    out_tmp = (loc_col[0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_col - 1) * original_image_height
                    tmp.append((int(col_anchor[k] * original_image_width), int(out_tmp)))
            coords[i] = tmp

    return coords


class EMA:
    """Suavizado exponencial simple para reducir jitter frame a frame antes
    de alimentar el controlador."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None

    def update(self, x):
        if x is None:
            return self.value
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value
        return self.value


def matched_pairs_by_y(left, right):
    """Empareja puntos de left/right que comparten exactamente el mismo y (es
    decir, el mismo indice de row_anchor k, valido simultaneamente en ambas
    lineas). Devuelve lista de (y, ancho_px=right_x-left_x)."""
    left_by_y = {p[1]: p[0] for p in left}
    right_by_y = {p[1]: p[0] for p in right}
    common_y = sorted(set(left_by_y) & set(right_by_y))
    return [(y, right_by_y[y] - left_by_y[y]) for y in common_y]


class WidthCalibrator:
    """Ajuste lineal online ancho_del_carril_px(y) = m*y + b, acumulado a
    partir de frames donde AMBAS lineas se detectan simultaneamente. Se usa
    para estimar donde deberia estar la linea NO detectada cuando solo una es
    visible (fallback de una sola linea, ver seccion 8.4/pendiente de
    docs/module1-lane-detection.md). La camara es estatica durante todo el
    video, asi que esta relacion (mas cerca de la camara = carril mas ancho en
    pixeles, por perspectiva) es constante para todo el video -> se acumula
    globalmente en vez de con una ventana/EMA."""

    MIN_SAMPLES = 20

    def __init__(self):
        self.n = 0
        self.sum_y = 0.0
        self.sum_y2 = 0.0
        self.sum_w = 0.0
        self.sum_yw = 0.0

    def add_samples(self, pairs):
        for y, w in pairs:
            self.n += 1
            self.sum_y += y
            self.sum_y2 += y * y
            self.sum_w += w
            self.sum_yw += y * w

    def is_ready(self):
        return self.n >= self.MIN_SAMPLES

    def width_at(self, y):
        if not self.is_ready():
            return None
        mean_w = self.sum_w / self.n
        denom = self.n * self.sum_y2 - self.sum_y ** 2
        if abs(denom) < 1e-6:
            return mean_w  # ys casi todos iguales, no se puede ajustar pendiente: usar promedio
        m = (self.n * self.sum_yw - self.sum_y * self.sum_w) / denom
        b = (self.sum_w - m * self.sum_y) / self.n
        est = m * y + b
        return est if est > 1e-3 else mean_w


def _fit_heading(points):
    """Puntos ordenados de lejos (y chica) a cerca (y grande, cerca del vehiculo).
    m=dx/dy: si m>0, el punto cercano esta mas a la derecha que el lejano, es
    decir siguiendo la linea desde el vehiculo HACIA ADELANTE (de cerca a lejos)
    x DISMINUYE -> el carril se curva hacia la IZQUIERDA. Por eso se niega
    atan(m): para que heading_deg > 0 signifique "se curva a la derecha",
    consistente con la convencion de lateral_error_px (ver docstring del modulo)
    y con como PIDController combina ambos terminos con el mismo signo."""
    if len(points) < 2:
        return None
    ys = np.array([p[1] for p in points], dtype=np.float64)
    xs = np.array([p[0] for p in points], dtype=np.float64)
    if np.ptp(ys) <= 1e-3:
        return None
    m, _b = np.polyfit(ys, xs, 1)
    return -math.degrees(math.atan(m))


def compute_lane_signal(coords, frame_w, camera_center_offset_px, lane_width_m, calibrator=None):
    """A partir de coords{1: ego-izq, 2: ego-der}, calcula:
      lateral_error_px, lateral_error_m (o None si no hay calibracion/deteccion),
      heading_deg, left_detected, right_detected, signal_source
    Ver convencion de signos en el docstring del modulo.

    Si solo se detecta una linea y ya hay calibracion suficiente (`calibrator`,
    ver WidthCalibrator), se hace un fallback estimando la posicion de la linea
    faltante con el ancho de carril calibrado en esa altura de imagen -- esto
    es una aproximacion (asume que el ancho de carril en px a esa fila es
    representativo, sin corregir por curvas cerradas donde la perspectiva
    puede distorsionar mas de un lado); validar en la pista real."""
    left = coords.get(1, [])
    right = coords.get(2, [])
    left_detected = len(left) > 0
    right_detected = len(right) > 0

    lateral_error_px = None
    lateral_error_m = None
    heading_deg = None
    lane_width_px = None
    signal_source = "none"

    vehicle_center_x = frame_w / 2.0 + camera_center_offset_px

    if left_detected and right_detected:
        signal_source = "both"

        if calibrator is not None:
            calibrator.add_samples(matched_pairs_by_y(left, right))

        # punto mas cercano al vehiculo = ultimo de la lista (row_anchor ordenado ascendente -> mayor y al final)
        bl = left[-1]
        br = right[-1]
        lane_center_x = (bl[0] + br[0]) / 2.0
        lane_width_px = br[0] - bl[0]
        lateral_error_px = lane_center_x - vehicle_center_x

        if lane_width_m is not None and lane_width_px > 1e-3:
            lateral_error_m = lateral_error_px / (lane_width_px / lane_width_m)

        # heading: ajustar una recta x = m*y + b a los puntos medios izq/der
        # compartiendo el mismo indice de row_anchor (incluyendo solo los k
        # presentes en ambos lados)
        n = min(len(left), len(right))
        mids = [((left[-n + k][0] + right[-n + k][0]) / 2.0, (left[-n + k][1] + right[-n + k][1]) / 2.0)
                for k in range(n)]
        heading_deg = _fit_heading(mids)

    elif left_detected or right_detected:
        signal_source = "left_only" if left_detected else "right_only"
        visible = left if left_detected else right
        vx, vy = visible[-1]

        est_width = calibrator.width_at(vy) if calibrator is not None else None
        if est_width is not None:
            lane_width_px = est_width
            lane_center_x = vx + est_width / 2.0 if left_detected else vx - est_width / 2.0
            lateral_error_px = lane_center_x - vehicle_center_x
            if lane_width_m is not None:
                lateral_error_m = lateral_error_px / (est_width / lane_width_m)

        # aproximacion: usar la pendiente de la unica linea visible como heading
        # (asume que es aprox. paralela al eje del carril)
        heading_deg = _fit_heading(visible)

    return {
        "lateral_error_px": lateral_error_px,
        "lateral_error_m": lateral_error_m,
        "heading_deg": heading_deg,
        "lane_width_px": lane_width_px,
        "left_detected": left_detected,
        "right_detected": right_detected,
        "signal_source": signal_source,
    }


def build_lane_band_polygon(left, right):
    """Poligono cerrado (izq de arriba->abajo, luego der de abajo->arriba) para
    rellenar visualmente el carril entre las dos lineas. Solo usa los `y` donde
    AMBAS lineas tienen un punto real (mismo indice de row_anchor) -- no
    extrapola, asi que en frames de fallback (una sola linea) no se dibuja
    banda, solo la linea detectada."""
    left_by_y = {p[1]: p[0] for p in left}
    right_by_y = {p[1]: p[0] for p in right}
    common_y = sorted(set(left_by_y) & set(right_by_y))
    if len(common_y) < 2:
        return None
    left_pts = [(left_by_y[y], y) for y in common_y]
    right_pts = [(right_by_y[y], y) for y in reversed(common_y)]
    return np.array(left_pts + right_pts, dtype=np.int32)


def draw_overlay(frame, coords, signal, frame_w):
    vis = frame.copy()
    colors = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 255, 255), 3: (255, 0, 255)}

    band = build_lane_band_polygon(coords.get(1, []), coords.get(2, []))
    if band is not None:
        overlay = vis.copy()
        cv2.fillPoly(overlay, [band], (0, 200, 0))
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    for lane_idx, pts in coords.items():
        for p in pts:
            cv2.circle(vis, p, 4, colors[lane_idx], -1)

    cx = int(frame_w / 2)
    cv2.line(vis, (cx, 0), (cx, vis.shape[0]), (255, 255, 255), 1)

    txt_err = "err_px: n/a"
    if signal["lateral_error_px"] is not None:
        txt_err = f"err_px: {signal['lateral_error_px']:+.1f}"
        if signal["lateral_error_m"] is not None:
            txt_err += f"  err_m: {signal['lateral_error_m']:+.3f}"
    txt_head = "heading: n/a"
    if signal["heading_deg"] is not None:
        txt_head = f"heading_deg: {signal['heading_deg']:+.2f}"
    txt_src = f"source: {signal['signal_source']}"

    for i, txt in enumerate([txt_err, txt_head, txt_src]):
        y = 25 + i * 25
        cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return vis


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="config .py de UFLD v2 (ej. configs/culane_res18.py)")
    p.add_argument("--weights", required=True, help="checkpoint .pth preentrenado")
    p.add_argument("--video", required=True, help="ruta de video, indice de camara (int) o URL http/rtsp")
    p.add_argument("--output", default=None, help="video anotado de salida (.mp4/.avi)")
    p.add_argument("--csv", default=None, help="ruta CSV con la senal por frame")
    p.add_argument("--device", default=None, choices=["cuda", "cpu"], help="por defecto: cuda si esta disponible")
    p.add_argument("--lane-width-m", type=float, default=None,
                    help="ancho real del carril en metros, para calibrar px->m usando el ancho detectado en el frame")
    p.add_argument("--camera-center-offset-px", type=int, default=0,
                    help="offset horizontal del centro optico de la camara respecto al eje central del chasis")
    p.add_argument("--smooth-alpha", type=float, default=1.0,
                    help="alpha de suavizado EMA (1.0 = sin suavizado, valores tipicos 0.2-0.5)")
    p.add_argument("--show", action="store_true", help="mostrar ventana de preview en vivo")
    p.add_argument("--max-frames", type=int, default=None, help="limite de frames a procesar (debug)")
    return p.parse_args()


def open_video_source(video_arg):
    # permite pasar un indice de camara como string ("0") ademas de rutas/URLs
    try:
        idx = int(video_arg)
        return cv2.VideoCapture(idx)
    except ValueError:
        return cv2.VideoCapture(video_arg)


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")
    if device == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True  # igual que demo.py original; acelera al usar tamano de input fijo

    cfg = build_cfg(args.config)
    net = build_model(cfg, device)
    net = load_weights(net, args.weights, device)

    img_transforms = transforms.Compose([
        transforms.Resize((int(cfg.train_height / cfg.crop_ratio), cfg.train_width)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    crop_size = cfg.train_height

    cap = open_video_source(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"no se pudo abrir la fuente de video: {args.video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] fuente: {args.video}  {frame_w}x{frame_h} @ {fps_in:.1f}fps")

    vout = None
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vout = cv2.VideoWriter(args.output, fourcc, fps_in, (frame_w, frame_h))

    csv_writer = None
    csv_file = None
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)) or ".", exist_ok=True)
        csv_file = open(args.csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame_idx", "t_s", "lateral_error_px", "lateral_error_m", "heading_deg",
            "lane_width_px", "left_detected", "right_detected", "signal_source",
            "lateral_error_px_smooth", "heading_deg_smooth",
        ])

    err_ema = EMA(args.smooth_alpha)
    head_ema = EMA(args.smooth_alpha)
    calibrator = WidthCalibrator()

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
            pil_img = Image.fromarray(img_rgb)
            x = img_transforms(pil_img)
            x = x[:, -crop_size:, :]
            x = x.unsqueeze(0).to(device)

            pred = net(x)
            coords = pred2coords_by_lane(
                pred, cfg.row_anchor, cfg.col_anchor,
                original_image_width=frame_w, original_image_height=frame_h,
            )
            signal = compute_lane_signal(
                coords, frame_w, args.camera_center_offset_px, args.lane_width_m, calibrator=calibrator,
            )

            err_smooth = err_ema.update(signal["lateral_error_px"])
            head_smooth = head_ema.update(signal["heading_deg"])

            if csv_writer is not None:
                csv_writer.writerow([
                    frame_idx, f"{frame_idx / fps_in:.3f}",
                    signal["lateral_error_px"], signal["lateral_error_m"], signal["heading_deg"],
                    signal["lane_width_px"], signal["left_detected"], signal["right_detected"],
                    signal["signal_source"], err_smooth, head_smooth,
                ])

            if vout is not None or args.show:
                vis = draw_overlay(frame_bgr, coords, signal, frame_w)
                if vout is not None:
                    vout.write(vis)
                if args.show:
                    cv2.imshow("UFLDv2 - error lateral / heading", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            frame_idx += 1
            if frame_idx % 30 == 0:
                elapsed = time.time() - t0
                print(f"[INFO] frame {frame_idx}  ({frame_idx / elapsed:.1f} fps procesados)")

    cap.release()
    if vout is not None:
        vout.release()
    if csv_file is not None:
        csv_file.close()
    if args.show:
        cv2.destroyAllWindows()

    elapsed = time.time() - t0
    print(f"[INFO] listo: {frame_idx} frames en {elapsed:.1f}s ({frame_idx / max(elapsed, 1e-6):.1f} fps promedio)")


if __name__ == "__main__":
    main()

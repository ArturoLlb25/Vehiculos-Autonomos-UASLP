"""
replay_from_vision.py
======================
Modulo 2 - Vehiculo Autonomo UASLP

Alimenta el PIDController (pid_controller.py) con la senal REAL de vision
generada por el modulo 1 (LaneDetection_UFLDv2/scripts/extract_lane_error.py:
columnas lateral_error_m, heading_deg, signal_source del CSV), en vez del
carril sintetico perfecto de pid.py. Sirve para sintonizar Kp/Ki/Kd contra
ruido real de vision (jitter frame a frame, tramos sin deteccion, fallback de
una sola linea) ANTES de conectar el controlador al EV3 por Bluetooth.

Importante: esto es un "replay" en LAZO ABIERTO, no una simulacion cerrada.
El error lateral grabado en el CSV viene de mover la camara del celular a mano
sobre la pista, no de un robot reaccionando a los comandos V/Omega -- por eso
NO se simula la trayectoria del robot (seria enganoso, el error real no
responde a esos comandos). Lo que si es valido y util: ver que tan suaves u
oscilantes serian los comandos V/Omega que el PID hubiera generado frente a
esta senal real, y si el controlador satura seguido.

Uso:
    python replay_from_vision.py --csv ../LaneDetection_UFLDv2/outputs/pista_uaslp_01_finetuned_fallback_signal.csv
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from pid_controller import LaneData, PIDController

SOURCE_COLORS = {
    "both": "#2ca02c",
    "left_only": "#ff7f0e",
    "right_only": "#1f77b4",
    "none": "#d62728",
}


def load_signal_csv(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def to_float_or_none(v):
    if v is None or v == "" or v == "None":
        return None
    return float(v)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="CSV generado por extract_lane_error.py")
    p.add_argument("--out-csv", default=None, help="CSV de salida con los comandos V/Omega (por defecto: <csv>.pid_commands.csv)")
    p.add_argument("--out-png", default=None, help="figura .png de salida (por defecto: <csv>.pid_replay.png)")
    p.add_argument("--kp-lateral", type=float, default=0.8)
    p.add_argument("--kp-angle", type=float, default=45.0)
    p.add_argument("--ki", type=float, default=0.005)
    p.add_argument("--kd", type=float, default=0.1)
    p.add_argument("--v-max", type=float, default=25.0, help="cm/s")
    p.add_argument("--max-turn-rate", type=float, default=1.5, help="rad/s, saturacion de Omega")
    p.add_argument("--show", action="store_true", help="mostrar la figura en una ventana ademas de guardarla")
    return p.parse_args()


def main():
    args = parse_args()
    rows = load_signal_csv(args.csv)
    if not rows:
        raise RuntimeError(f"{args.csv} esta vacio")

    ts = np.array([float(r["t_s"]) for r in rows])
    dts = np.diff(ts)
    dt = float(np.median(dts)) if len(dts) else 1.0 / 30.0
    print(f"[INFO] {len(rows)} frames, dt estimado = {dt:.4f}s ({1/dt:.1f} fps)")

    controller = PIDController(
        Kp_lateral=args.kp_lateral, Kp_angle=args.kp_angle, Ki=args.ki, Kd=args.kd,
        V_max=args.v_max, dt=dt, max_turn_rate_rad=args.max_turn_rate,
    )

    V_list, Omega_list, err_cm_list, head_list, detected_list, source_list = [], [], [], [], [], []

    for r in rows:
        err_m = to_float_or_none(r.get("lateral_error_m"))
        head_deg = to_float_or_none(r.get("heading_deg"))
        source = r.get("signal_source", "none")
        detected = err_m is not None and head_deg is not None

        # el controlador (y el modelo Robot L=15cm/R=2.8cm) esta en cm, el CSV
        # del modulo 1 da metros -> convertir
        err_cm = err_m * 100.0 if detected else 0.0
        head = head_deg if detected else 0.0

        lane_data = LaneData(err_cm, head, lane_detected=detected)
        V, Omega = controller.calculate_commands(lane_data)

        V_list.append(V)
        Omega_list.append(Omega)
        err_cm_list.append(err_cm if detected else np.nan)
        head_list.append(head if detected else np.nan)
        detected_list.append(detected)
        source_list.append(source)

    V_arr = np.array(V_list)
    Omega_arr = np.array(Omega_list)
    detected_arr = np.array(detected_list)

    pct_detected = 100 * detected_arr.sum() / len(detected_arr)
    pct_saturated = 100 * np.sum(np.abs(Omega_arr) >= args.max_turn_rate * 0.999) / len(Omega_arr)
    print(f"[INFO] frames con senal usable: {pct_detected:.1f}%")
    print(f"[INFO] Omega saturado (|Omega|>={args.max_turn_rate} rad/s): {pct_saturated:.1f}% de los frames")
    print(f"[INFO] Omega: media={np.mean(Omega_arr):+.3f}  desv.std={np.std(Omega_arr):.3f}  max_abs={np.max(np.abs(Omega_arr)):.3f} rad/s")
    print(f"[INFO] V: media={np.mean(V_arr):.2f} cm/s (V_max={args.v_max})")

    out_csv = args.out_csv or (os.path.splitext(args.csv)[0] + ".pid_commands.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "lateral_error_cm", "heading_deg", "lane_detected", "signal_source", "V_cmd_cms", "Omega_cmd_rads"])
        for i in range(len(rows)):
            w.writerow([ts[i], err_cm_list[i], head_list[i], detected_list[i], source_list[i], V_arr[i], Omega_arr[i]])
    print(f"[INFO] comandos guardados en {out_csv}")

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    ax = axes[0]
    for src, color in SOURCE_COLORS.items():
        mask = np.array([s == src for s in source_list])
        if mask.any():
            ax.scatter(ts[mask], np.array(err_cm_list)[mask], s=6, color=color, label=f"error lateral ({src})")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("error lateral (cm)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Replay PID sobre vision real -- Kp_lat={args.kp_lateral} Kp_ang={args.kp_angle} Ki={args.ki} Kd={args.kd}")

    ax2 = axes[1]
    ax2.plot(ts, Omega_arr, color="#9467bd", linewidth=1)
    ax2.axhline(args.max_turn_rate, color="red", linestyle="--", linewidth=0.8, label="saturacion")
    ax2.axhline(-args.max_turn_rate, color="red", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Omega comandado (rad/s)")
    ax2.legend(loc="upper right", fontsize=8)

    ax3 = axes[2]
    ax3.plot(ts, V_arr, color="#17becf", linewidth=1)
    ax3.set_ylabel("V comandado (cm/s)")
    ax3.set_xlabel("tiempo (s)")

    plt.tight_layout()
    out_png = args.out_png or (os.path.splitext(args.csv)[0] + ".pid_replay.png")
    plt.savefig(out_png, dpi=130)
    print(f"[INFO] figura guardada en {out_png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

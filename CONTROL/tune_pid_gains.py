"""
tune_pid_gains.py
==================
Modulo 2 - Vehiculo Autonomo UASLP

Barrido de ganancias (Kp_lateral, Kp_angle, Ki, Kd) sobre la senal REAL del
modulo 1 (mismo CSV que usa replay_from_vision.py), para encontrar una
combinacion que no sature el comando Omega casi siempre (como pasaba con las
ganancias originales de pid.py: Kp_angle=45 -> 86.9% saturado) y que ademas no
sea demasiado ruidosa/oscilante frame a frame.

Es el mismo tipo de replay de LAZO ABIERTO que replay_from_vision.py (ver su
docstring) -- el objetivo aqui no es "seguir la trayectoria perfecta" (no hay
trayectoria real que seguir, el error viene de mover la camara a mano), sino
elegir ganancias que den una respuesta proporcional, suave y sin saturar la
mayoria del tiempo frente al ruido real de vision, antes de probar en el EV3.

Uso:
    python tune_pid_gains.py --csv ../LaneDetection_UFLDv2/outputs/pista_uaslp_01_finetuned_fallback_signal.csv
"""
import argparse
import csv

import numpy as np

from pid_controller import LaneData, PIDController


def load_signal(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            err_m = r.get("lateral_error_m")
            head = r.get("heading_deg")
            detected = err_m not in (None, "", "None") and head not in (None, "", "None")
            rows.append({
                "t_s": float(r["t_s"]),
                "err_cm": float(err_m) * 100.0 if detected else 0.0,
                "head_deg": float(head) if detected else 0.0,
                "detected": detected,
            })
    return rows


def run_combo(rows, dt, kp_lateral, kp_angle, ki, kd, v_max, max_turn_rate):
    controller = PIDController(kp_lateral, kp_angle, ki, kd, v_max, dt, max_turn_rate_rad=max_turn_rate)
    omegas = np.empty(len(rows))
    for i, r in enumerate(rows):
        lane_data = LaneData(r["err_cm"], r["head_deg"], lane_detected=r["detected"])
        _, omega = controller.calculate_commands(lane_data)
        omegas[i] = omega

    pct_saturated = 100 * np.mean(np.abs(omegas) >= max_turn_rate * 0.999)
    jitter = np.std(np.diff(omegas))  # que tan brusco cambia frame a frame
    mean_abs_omega = np.mean(np.abs(omegas))
    return pct_saturated, jitter, mean_abs_omega, omegas


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--v-max", type=float, default=25.0)
    p.add_argument("--max-turn-rate", type=float, default=1.5)
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()

    rows = load_signal(args.csv)
    ts = np.array([r["t_s"] for r in rows])
    dt = float(np.median(np.diff(ts)))
    print(f"[INFO] {len(rows)} frames, dt={dt:.4f}s")

    kp_lateral_grid = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
    kp_angle_grid = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    ki_grid = [0.0, 0.002, 0.005, 0.01]
    kd_grid = [0.0, 0.05, 0.1, 0.2]

    results = []
    for kp_lat in kp_lateral_grid:
        for kp_ang in kp_angle_grid:
            for ki in ki_grid:
                for kd in kd_grid:
                    pct_sat, jitter, mean_abs, _ = run_combo(
                        rows, dt, kp_lat, kp_ang, ki, kd, args.v_max, args.max_turn_rate,
                    )
                    results.append((pct_sat, jitter, mean_abs, kp_lat, kp_ang, ki, kd))

    # OJO: minimizar saturacion+jitter a secas es una trampa -- el "optimo" trivial
    # es apagar el controlador (ganancias ~0), que nunca satura ni oscila pero
    # tampoco corrige nada. Filtramos primero por saturacion baja (<=5%, ya
    # descarta el modo todo-o-nada de las ganancias originales) y DENTRO de eso
    # buscamos el controlador MAS reactivo (|Omega| medio mas alto), no el mas
    # apagado -- asi se corrige de verdad sin saturar casi siempre.
    SAT_LIMIT = 5.0
    low_sat = [r for r in results if r[0] <= SAT_LIMIT]
    low_sat.sort(key=lambda r: -r[2])  # mean_abs_omega descendente

    print(f"\n[INFO] {len(results)} combinaciones probadas, {len(low_sat)} con saturacion <= {SAT_LIMIT}%.")
    print(f"[INFO] de esas, las {args.top} MAS reactivas (mayor |Omega| medio sin saturar casi nunca):\n")
    print(f"{'%satur':>8} {'jitter':>8} {'|Omega|':>8} {'Kp_lat':>8} {'Kp_ang':>8} {'Ki':>8} {'Kd':>8}")
    for pct_sat, jitter, mean_abs, kp_lat, kp_ang, ki, kd in low_sat[:args.top]:
        print(f"{pct_sat:8.1f} {jitter:8.3f} {mean_abs:8.3f} {kp_lat:8.3f} {kp_ang:8.3f} {ki:8.4f} {kd:8.3f}")

    print("\n[INFO] para referencia, ganancias originales de pid.py (Kp_lat=0.8, Kp_ang=45, Ki=0.005, Kd=0.1):")
    pct_sat, jitter, mean_abs, _ = run_combo(rows, dt, 0.8, 45.0, 0.005, 0.1, args.v_max, args.max_turn_rate)
    print(f"  %saturado={pct_sat:.1f}  jitter={jitter:.3f}  |Omega| medio={mean_abs:.3f}")


if __name__ == "__main__":
    main()

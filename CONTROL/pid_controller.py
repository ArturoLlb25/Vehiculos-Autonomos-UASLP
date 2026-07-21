"""
pid_controller.py
==================
Modulo 2 - Vehiculo Autonomo UASLP

Version reutilizable (importable) del controlador PID prototipado en pid.py
(mismas formulas y ganancias iniciales, solo reorganizado para poder usarse
tanto en la simulacion de circuito sintetico original como en
replay_from_vision.py, que lo alimenta con datos REALES del modulo 1
(LaneDetection_UFLDv2/scripts/extract_lane_error.py) en vez de un carril
inventado.

Unidades: todo en centimetros/segundos/grados, igual que pid.py y el modelo
cinematico Robot (L=15cm, R=2.8cm) -- ver replay_from_vision.py para la
conversion de lateral_error_m (metros, del CSV del modulo 1) a cm.
"""
import math


class LaneData:
    """Datos de carril para un instante dado, ya sea de vision real o
    simulada. lookahead_point/lookahead_distance son opcionales -- solo los
    usa Pure Pursuit (puirse.py), no el PID."""

    def __init__(self, lateral_error, heading_angle, lookahead_point=None,
                 lookahead_distance=None, lane_detected=True):
        self.lateral_error = lateral_error
        self.heading_angle = heading_angle
        self.lookahead_point = lookahead_point
        self.lookahead_distance = lookahead_distance
        self.lane_detected = lane_detected


class Robot:
    """Modelo cinematico de robot diferencial (identico a pid.py/pp.py/puirse.py)."""

    L = 15.0  # Distancia entre ruedas (cm)
    R = 2.8   # Radio de la rueda (cm)

    def __init__(self, x=0.0, y=0.0, heading=0.0):
        self.x = x
        self.y = y
        self.heading = heading
        self.history = [(x, y, heading)]

    def update_position(self, V_R_cmd, V_L_cmd, dt):
        V = (V_R_cmd * self.R + V_L_cmd * self.R) / 2
        Omega = (V_R_cmd * self.R - V_L_cmd * self.R) / self.L

        self.x += V * math.cos(self.heading) * dt
        self.y += V * math.sin(self.heading) * dt
        self.heading += Omega * dt
        self.heading = math.atan2(math.sin(self.heading), math.cos(self.heading))
        self.history.append((self.x, self.y, self.heading))
        return V, Omega


class PIDController:
    """Controlador PID (doble P para posicion lateral y angulo de heading, I y D
    sobre el error lateral) -- misma logica que pid.py."""

    def __init__(self, Kp_lateral, Kp_angle, Ki, Kd, V_max, dt, max_turn_rate_rad=1.5):
        self.Kp_lateral = Kp_lateral
        self.Kp_angle = Kp_angle
        self.Ki = Ki
        self.Kd = Kd
        self.V_max = V_max
        self.dt = dt
        self.MAX_TURN_RATE_RAD = max_turn_rate_rad

        self.integral_error = 0.0
        self.last_lateral_error = 0.0

    def reset(self):
        self.integral_error = 0.0
        self.last_lateral_error = 0.0

    def calculate_commands(self, lane_data):
        if not lane_data.lane_detected:
            return 0.0, 0.0

        e = lane_data.lateral_error
        psi = math.radians(lane_data.heading_angle)

        Omega_P = -(self.Kp_lateral * e + self.Kp_angle * psi)

        self.integral_error += e * self.dt
        Omega_I = -self.Ki * self.integral_error

        derivative_error = (e - self.last_lateral_error) / self.dt
        Omega_D = -self.Kd * derivative_error

        Omega = Omega_P + Omega_I + Omega_D
        self.last_lateral_error = e

        Omega = max(min(Omega, self.MAX_TURN_RATE_RAD), -self.MAX_TURN_RATE_RAD)

        V = self.V_max * (1.0 - abs(Omega) / self.MAX_TURN_RATE_RAD)
        V = max(V, 5.0)

        return V, Omega

    def transform_to_wheel_velocities(self, V, Omega, R, L, max_rad_s=25.0):
        V_R_rad_s = (V / R) + (Omega * L) / (2 * R)
        V_L_rad_s = (V / R) - (Omega * L) / (2 * R)
        V_R_rad_s = max(min(V_R_rad_s, max_rad_s), -max_rad_s)
        V_L_rad_s = max(min(V_L_rad_s, max_rad_s), -max_rad_s)
        return V_R_rad_s, V_L_rad_s

import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# --- 1. ESTRUCTURAS DE DATOS Y CLASES ---

class LaneData:
    #Clase para contener los datos de error obtenidos por la 'Visión'
    def __init__(self, lateral_error, heading_angle, lane_detected=True):
        self.lateral_error = lateral_error
        self.heading_angle = heading_angle
        self.lane_detected = lane_detected

class Robot:
    #Clase que implementa el modelo cinemático del robot diferencial
    L = 15.0  # Distancia entre ruedas (Ancho del robot, cm)
    R = 2.8   # Radio de la rueda (cm)
    
    def __init__(self, x=0.0, y=0.0, heading=0.0):
        self.x = x
        self.y = y
        self.heading = heading 
        self.history = [(x, y, heading)]

    def update_position(self, V_R_cmd, V_L_cmd, dt):
        
        # Actualiza la posición del robot basándose en los comandos de velocidad de las ruedas.
        # Esta es la implementación de la ODOMETRÍA, como se vio en el video.
        
        # Calcular Velocidad Lineal (V) y Angular (Omega) del robot
        V = (V_R_cmd * self.R + V_L_cmd * self.R) / 2
        Omega = (V_R_cmd * self.R - V_L_cmd * self.R) / self.L
        
        # Actualización de la posición (Fórmulas de Odometría)
        self.x += V * math.cos(self.heading) * dt
        self.y += V * math.sin(self.heading) * dt
        self.heading += Omega * dt
        
        # Normalizar el ángulo de rumbo (heading) a [-pi, pi]
        self.heading = math.atan2(math.sin(self.heading), math.cos(self.heading))
        self.history.append((self.x, self.y, self.heading))
        return V, Omega

class PIDController:
    
    # Controlador Proporcional-Integral-Derivativo (PID)
    # Aplica P a los errores Lateral y Angular, e I y D al error Lateral.
    
    def __init__(self, Kp_lateral, Kp_angle, Ki, Kd, V_max, dt):
        self.Kp_lateral = Kp_lateral
        self.Kp_angle = Kp_angle
        self.Ki = Ki  # Ganancia Integral
        self.Kd = Kd  # Ganancia Derivativa
        self.V_max = V_max
        self.dt = dt
        self.MAX_TURN_RATE_RAD = 1.5
        
        # Variables de estado para I y D
        self.integral_error = 0.0
        self.last_lateral_error = 0.0
        
    def calculate_commands(self, lane_data):
        if not lane_data.lane_detected:
            return 0.0, 0.0 

        e = lane_data.lateral_error # Error Lateral (posición)
        psi = math.radians(lane_data.heading_angle) # Error Angular (orientación)

        # 1. TÉRMINO PROPORCIONAL (Doble P)
        # Controla la dirección basándose en el error actual de posición y ángulo.
        Omega_P = -(self.Kp_lateral * e + self.Kp_angle * psi)

        # 2. TÉRMINO INTEGRAL
        # Acumula el error lateral para corregir errores de estado estacionario (drift).
        self.integral_error += e * self.dt
        Omega_I = -self.Ki * self.integral_error

        # 3. TÉRMINO DERIVATIVO
        # Responde a la tasa de cambio del error (amortigua oscilaciones).
        derivative_error = (e - self.last_lateral_error) / self.dt
        Omega_D = -self.Kd * derivative_error
        
        # 4. SUMA TOTAL (Comando de Velocidad Angular)
        Omega = Omega_P + Omega_I + Omega_D

        # Actualizar el estado para el siguiente ciclo
        self.last_lateral_error = e
        
        # Saturación de Omega para evitar giros imposibles
        Omega = max(min(Omega, self.MAX_TURN_RATE_RAD), -self.MAX_TURN_RATE_RAD)

        # Velocidad Lineal: Se reduce con giros fuertes para estabilidad
        V = self.V_max * (1.0 - abs(Omega) / self.MAX_TURN_RATE_RAD)
        V = max(V, 5.0) # Mínima velocidad de avance

        return V, Omega
    
    def transform_to_wheel_velocities(self, V, Omega, R, L):
        # Convierte V y Omega en velocidades angulares para las ruedas (rad/s).
        MAX_RAD_S = 25.0 # Límite de velocidad del motor (simulado)
        
        # Fórmulas de Cinemática Inversa: De V/Omega a VR/VL
        V_R_rad_s = (V / R) + (Omega * L) / (2 * R)
        V_L_rad_s = (V / R) - (Omega * L) / (2 * R)
        
        # Saturación de los comandos a las ruedas
        V_R_rad_s = max(min(V_R_rad_s, MAX_RAD_S), -MAX_RAD_S)
        V_L_rad_s = max(min(V_L_rad_s, MAX_RAD_S), -MAX_RAD_S)
        return V_R_rad_s, V_L_rad_s


# --- 2. GENERACIÓN DEL CIRCUITO COMPLEJO CERRADO (CORREGIDO) ---

def generate_complex_lane_path():
    # Genera la trayectoria compleja sin artefactos de cierre.
    path = []
    
    # 1. TRAMO RECTO INICIAL
    x = np.arange(0, 50, 1)
    y = np.zeros_like(x)
    path.extend(list(zip(x, y)))
    
    # 2. CURVA SUAVE (Radio 100)
    r_suave = 100
    centro = (50, r_suave)
    theta = np.linspace(-math.pi / 2, 0, 50) 
    x_c = centro[0] + r_suave * np.cos(theta)
    y_c = centro[1] + r_suave * np.sin(theta)
    path.extend(list(zip(x_c[1:], y_c[1:])))
    
    # 3. TRAMO RECTO VERTICAL
    current_x = path[-1][0]
    current_y = path[-1][1]
    y = np.arange(current_y, 150, 1)
    x = np.full_like(y, current_x)
    path.extend(list(zip(x[1:], y[1:])))

    # 4. GIRO CERRADO (Radio 50)
    r_cerrado = 50
    centro = (100, 150) 
    theta = np.linspace(0, math.pi / 2, 50) 
    x_c = centro[0] + r_cerrado * np.cos(theta)
    y_c = centro[1] + r_cerrado * np.sin(theta)
    path.extend(list(zip(x_c[1:], y_c[1:])))
    
    # 5. TRAMO RECTO HORIZONTAL DE REGRESO
    current_x = path[-1][0]
    current_y = path[-1][1]
    x = np.arange(current_x, 50, -1)
    y = np.full_like(x, current_y)
    path.extend(list(zip(x[1:], y[1:])))

    # 6. CURVA DE CIERRE FINAL (Diagonal)
    current_x = path[-1][0]
    current_y = path[-1][1]
    x = np.linspace(current_x, 0, 50)
    y = np.linspace(current_y, 0, 50)
    path.extend(list(zip(x[1:], y[1:])))

    path_array = np.array(path)
    return path_array

LANE_PATH = generate_complex_lane_path()

# --- 3. CÁLCULO DE DATOS SIMULADOS PARA EL CONTROL ---
def calculate_complex_lanedata_for_pp(robot_x, robot_y, robot_heading):
    
    # Simula la detección de línea: encuentra el punto más cercano 
    # y calcula el error lateral y angular.
    
    path = LANE_PATH
    distances = np.sqrt((path[:, 0] - robot_x)**2 + (path[:, 1] - robot_y)**2)
    closest_index = np.argmin(distances)
    closest_point = path[closest_index]
    
    # Estimar el vector tangente del carril en el punto más cercano
    if closest_index == len(path) - 1:
        tangent_vec = path[closest_index] - path[closest_index - 1]
    elif closest_index == 0:
        tangent_vec = path[closest_index + 1] - path[closest_index]
    else:
        tangent_vec = (path[closest_index + 1] - path[closest_index - 1]) / 2
    
    # Ángulo deseado del carril
    tangent_angle = math.atan2(tangent_vec[1], tangent_vec[0])
    
    # Calcular el error lateral (distancia perpendicular)
    robot_to_closest_vec = np.array([robot_x, robot_y]) - closest_point
    normal_vec_x = -tangent_vec[1] 
    normal_vec_y = tangent_vec[0]  
    lateral_error = (robot_to_closest_vec[0] * normal_vec_x + 
                     robot_to_closest_vec[1] * normal_vec_y) / np.linalg.norm(tangent_vec)
    
    # Calcular el error angular
    heading_error_rad = robot_heading - tangent_angle
    heading_error_rad = math.atan2(math.sin(heading_error_rad), math.cos(heading_error_rad))
    heading_error_deg = math.degrees(heading_error_rad)
    
    return LaneData(lateral_error, heading_error_deg)


# --- 4. CONFIGURACIÓN DE LA ANIMACIÓN Y SIMULACIÓN ---

# PARÁMETROS DE SINTONÍA (Tuning) para PID
# Nota para mi mismo: Los Ki y Kd son iniciales, puede que necesiten mucha sintonía.
Kp_LATERAL = 0.8  # P para el error de posición (lateral)
Kp_ANGLE = 45.0   # P para el error de orientación (angular)
Ki_LATERAL = 0.005 # I para corregir la deriva de estado estacionario (steady-state error)
Kd_LATERAL = 0.1  # D para amortiguar oscilaciones


V_MAX = 25.0      
DT = 0.1          # Paso de tiempo para la simulación

# Inicialización
initial_heading = math.atan2(LANE_PATH[1, 1] - LANE_PATH[0, 1], LANE_PATH[1, 0] - LANE_PATH[0, 0])
robot = Robot(x=LANE_PATH[0, 0], y=LANE_PATH[0, 1], heading=initial_heading)
controller = PIDController(Kp_LATERAL, Kp_ANGLE, Ki_LATERAL, Kd_LATERAL, V_MAX, DT)

# Configuración de la figura
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_title(f'Control PID Completo - Kp_lat={Kp_LATERAL}, Ki={Ki_LATERAL}, Kd={Kd_LATERAL}')
ax.set_xlabel('Posición X (cm)')
ax.set_ylabel('Posición Y (cm)')
ax.grid(True)
ax.axis('equal')

# Dibujar el carril
ax.plot(LANE_PATH[:, 0], LANE_PATH[:, 1], 'k--', label='Centro del Carril')

# Elementos dinámicos
robot_path, = ax.plot([], [], 'b-', label='Trayectoria del Robot', linewidth=2)
robot_marker, = ax.plot([], [], 'ro', markersize=10)

def draw_robot_arrow(ax, x, y, heading, length=8.0, color='red'):
    dx = length * math.cos(heading)
    dy = length * math.sin(heading)
    return ax.arrow(x, y, dx, dy, width=2, head_width=5, head_length=5, fc=color, ec=color)

def init():
    robot_path.set_data([], [])
    robot_marker.set_data([], [])
    return [robot_path, robot_marker]

current_arrow = None

def animate(frame):
    global robot, current_arrow
    
    # 1. Detección (Input Visual)
    lane_data = calculate_complex_lanedata_for_pp(robot.x, robot.y, robot.heading)
    
    # 2. Decisión (Control PID)
    V, Omega = controller.calculate_commands(lane_data) 
    
    # 3. Actuación (Cinemática)
    V_R_cmd, V_L_cmd = controller.transform_to_wheel_velocities(V, Omega, robot.R, robot.L)
    robot.update_position(V_R_cmd, V_L_cmd, DT)
    
    # Actualizar Visualización
    if current_arrow:
        current_arrow.remove()
    current_arrow = draw_robot_arrow(ax, robot.x, robot.y, robot.heading, length=8.0)
    
    x_hist = [h[0] for h in robot.history]
    y_hist = [h[1] for h in robot.history]
    robot_path.set_data(x_hist, y_hist)
    robot_marker.set_data([robot.x], [robot.y]) 
    
    ax.set_xlim(0, 250)
    ax.set_ylim(-50, 250)
    
    # Condición de reinicio
    if robot.x < 10 and robot.y < 10 and len(robot.history) > 50:
        print("Circuito completado. Reiniciando trayectoria visual.")
        robot.history = [(robot.x, robot.y, robot.heading)] 
        
    return robot_path, robot_marker, current_arrow

anim = FuncAnimation(fig, animate, init_func=init, frames=range(600), 
                     interval=50, blit=False, repeat=True)

plt.legend(loc='lower left')
plt.show()
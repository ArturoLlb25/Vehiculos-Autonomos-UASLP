import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np # Necesario para el nuevo cálculo de trayectoria

# --- 1. ESTRUCTURAS DE DATOS Y CLASES (Sin Cambios en la Lógica Central) ---

class LaneData:
    # ... (Clase LaneData igual) ...
    def __init__(self, lateral_error, heading_angle, lookahead_point, lookahead_distance, lane_detected=True):
        self.lateral_error = lateral_error
        self.heading_angle = heading_angle
        self.lookahead_point = lookahead_point 
        self.lookahead_distance = lookahead_distance
        self.lane_detected = lane_detected

class Robot:
    # ... (Clase Robot igual) ...
    L = 15.0  
    R = 2.8   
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

class PurePursuitController:
    # ... (Clase PurePursuitController igual) ...
    def __init__(self, V_max):
        self.V_max = V_max
        self.MAX_TURN_RATE_RAD = 1.5

    def calculate_commands(self, lane_data, current_speed):
        if not lane_data.lane_detected:
            return 0.0, 0.0 

        tx, ty = lane_data.lookahead_point
        Ld = lane_data.lookahead_distance

        if Ld == 0.0:
            return self.V_max, 0.0
            
        alpha = math.atan2(ty, tx)

        V = self.V_max 
        Omega = (2 * V * math.sin(alpha)) / Ld
        
        Omega = max(min(Omega, self.MAX_TURN_RATE_RAD), -self.MAX_TURN_RATE_RAD)

        V_cmd = self.V_max * (1.0 - abs(Omega) / self.MAX_TURN_RATE_RAD)
        V_cmd = max(V_cmd, 5.0)
        
        return V_cmd, Omega
    
    def transform_to_wheel_velocities(self, V, Omega, R, L):
        MAX_RAD_S = 25.0
        V_R_rad_s = (V / R) + (Omega * L) / (2 * R)
        V_L_rad_s = (V / R) - (Omega * L) / (2 * R)
        V_R_rad_s = max(min(V_R_rad_s, MAX_RAD_S), -MAX_RAD_S)
        V_L_rad_s = max(min(V_L_rad_s, MAX_RAD_S), -MAX_RAD_S)
        return V_R_rad_s, V_L_rad_s

# --- 2. GENERACIÓN DEL CIRCUITO COMPLEJO CERRADO ---

def generate_complex_lane_path():
    """Genera la trayectoria compleja sin artefactos de cierre."""
    path = []
    
    # --- 1. TRAMO RECTO INICIAL (0, 0) a (50, 0) ---
    x = np.arange(0, 50, 1)
    y = np.zeros_like(x)
    path.extend(list(zip(x, y)))
    
    # --- 2. CURVA SUAVE (Radio 100) ---
    # Comienza en (50, 0). Queremos que el centro sea (50, 100)
    r_suave = 100
    centro = (50, r_suave)
    # Ángulo: De -90 grados (-pi/2) a 0 grados (0)
    theta = np.linspace(-math.pi / 2, 0, 50) 
    x_c = centro[0] + r_suave * np.cos(theta)
    y_c = centro[1] + r_suave * np.sin(theta)
    path.extend(list(zip(x_c[1:], y_c[1:])))
    
    # --- 3. TRAMO RECTO VERTICAL (150, 100) a (150, 150) ---
    # El punto anterior terminó cerca de (150, 100). Queremos ir a (150, 150).
    current_x = path[-1][0]
    current_y = path[-1][1]
    y = np.arange(current_y, 150, 1)
    x = np.full_like(y, current_x)
    path.extend(list(zip(x[1:], y[1:])))

    # --- 4. GIRO CERRADO (~90 grados) (Radio 50) ---
    # Comienza en (150, 150). Queremos terminar en (100, 200).
    r_cerrado = 50
    centro = (100, 150) # Centro en (100, 150)
    # Ángulo: De 0 a 90 grados (pi/2)
    theta = np.linspace(0, math.pi / 2, 50) 
    x_c = centro[0] + r_cerrado * np.cos(theta)
    y_c = centro[1] + r_cerrado * np.sin(theta)
    path.extend(list(zip(x_c[1:], y_c[1:])))
    
    # --- 5. TRAMO RECTO HORIZONTAL DE REGRESO (100, 200) a (50, 200) ---
    current_x = path[-1][0]
    current_y = path[-1][1]
    x = np.arange(current_x, 50, -1)
    y = np.full_like(x, current_y)
    path.extend(list(zip(x[1:], y[1:])))

    # --- 6. CURVA DE CIERRE FINAL (De 50, 200 a 0, 0) ---
    # Para ser exactos al circuito de tu imagen, la última parte era una diagonal.
    current_x = path[-1][0]
    current_y = path[-1][1]
    x = np.linspace(current_x, 0, 50)
    y = np.linspace(current_y, 0, 50)
    path.extend(list(zip(x[1:], y[1:])))

    path_array = np.array(path)
    return path_array

LANE_PATH = generate_complex_lane_path()

def find_lookahead_point(robot_x, robot_y, Ld):
    """
    Busca el punto en la trayectoria del carril que está a una distancia Ld del robot.
    Esta es una implementación simplificada del Pure Pursuit original.
    """
    path = LANE_PATH
    
    # Distancia euclidiana de cada punto del carril al robot
    distances = np.sqrt((path[:, 0] - robot_x)**2 + (path[:, 1] - robot_y)**2)
    
    # Encontrar todos los puntos que están más o menos a Ld de distancia
    # Usaremos una ventana de búsqueda
    target_indices = np.where((distances > Ld * 0.9) & (distances < Ld * 1.1))[0]
    
    if len(target_indices) == 0:
        # Si no se encuentra un punto dentro de la ventana, usar el punto más cercano o el final
        # Devolvemos el punto más cercano al robot para que al menos apunte en la dirección correcta
        closest_index = np.argmin(distances)
        return path[closest_index]
    
    # Elegir el punto más lejano dentro de la ventana (más adelante en la trayectoria)
    # Esto simula un seguimiento progresivo
    target_point = path[target_indices[-1]] 
    
    return target_point

def calculate_complex_lanedata(robot_x, robot_y, robot_heading, Ld_simulated):
    """
    Simula el detector encontrando el punto de mira y transformándolo a coordenadas locales.
    """
    # 1. Encontrar el punto de mira GLOBAL (x_target, y_target)
    target_point = find_lookahead_point(robot_x, robot_y, Ld_simulated)
    x_target, y_target = target_point
    
    # 2. Transformar el objetivo a coordenadas LOCALES del robot
    dx = x_target - robot_x
    dy = y_target - robot_y
    
    cos_h = math.cos(-robot_heading)
    sin_h = math.sin(-robot_heading)
    
    tx = cos_h * dx - sin_h * dy # Eje X local (hacia adelante)
    ty = sin_h * dx + cos_h * dy # Eje Y local (lateral)
    
    # Error Lateral simplificado (solo para información)
    distances = np.sqrt((LANE_PATH[:, 0] - robot_x)**2 + (LANE_PATH[:, 1] - robot_y)**2)
    closest_index = np.argmin(distances)
    closest_point = LANE_PATH[closest_index]
    
    # Error lateral: Distancia perpendicular al carril (muy simplificado aquí)
    lateral_error = math.sqrt(dx**2 + dy**2) * math.sin(math.atan2(ty, tx))
    
    return LaneData(lateral_error, 0.0, (tx, ty), Ld_simulated)

# --- 3. CONFIGURACIÓN DE LA ANIMACIÓN ---

# PARÁMETROS DE SINTONÍA (Tuning)
V_MAX = 30.0      
LD_SIMULATED = 7.0 # ¡CRÍTICO para este circuito!
DT = 0.1          

# Inicialización
robot = Robot(x=LANE_PATH[0, 0], y=LANE_PATH[0, 1], heading=0.0)
controller = PurePursuitController(V_MAX)

# Configuración de la gráfica
fig, ax = plt.subplots(figsize=(8, 8)) # Cuadrado para un circuito más complejo
ax.set_title(f'Control Pure Pursuit - Ld={LD_SIMULATED} cm (Circuito Cerrado)')
ax.set_xlabel('Posición X (cm)')
ax.set_ylabel('Posición Y (cm)')
ax.grid(True)
ax.axis('equal')

# Dibujar el carril (el nuevo circuito)
ax.plot(LANE_PATH[:, 0], LANE_PATH[:, 1], 'k--', label='Centro del Carril')

# Elementos a animar
robot_path, = ax.plot([], [], 'b-', label='Trayectoria del Robot', linewidth=2)
robot_marker, = ax.plot([], [], 'ro', markersize=10)
robot_heading_line, = ax.plot([], [], 'r-', linewidth=2)
lookahead_point_marker, = ax.plot([], [], 'gx', markersize=10, label='Punto de Mira (Lookahead)')

# Función para dibujar la flecha (reemplaza la línea simple)
def draw_robot_arrow(ax, x, y, heading, length=8.0, color='red'):
    dx = length * math.cos(heading)
    dy = length * math.sin(heading)
    # Dibujar la flecha
    return ax.arrow(x, y, dx, dy, width=2, head_width=5, head_length=5, fc=color, ec=color)


# Función de inicialización
def init():
    robot_path.set_data([], [])
    robot_marker.set_data([], [])
    # Reiniciamos la lista de artistas ya que la flecha es un objeto diferente
    return [robot_path, robot_marker, lookahead_point_marker]

# Lista global para contener la flecha de orientación
current_arrow = None

# Bucle de animación
def animate(frame):
    global robot, current_arrow
    
    # 1. Obtener los datos simulados del carril (LaneData)
    lane_data = calculate_complex_lanedata(robot.x, robot.y, robot.heading, LD_SIMULATED)

    # 2. El controlador calcula V y Omega
    V, Omega = controller.calculate_commands(lane_data, V_MAX) 

    # 3. Transforma V y Omega a comandos de motor
    V_R_cmd, V_L_cmd = controller.transform_to_wheel_velocities(V, Omega, robot.R, robot.L)
    
    # 4. El robot avanza un paso (Modelo Cinemático)
    robot.update_position(V_R_cmd, V_L_cmd, DT)
    
    # --- Actualizar la visualización ---
    
    # Eliminar la flecha anterior
    if current_arrow:
        current_arrow.remove()
    
    # Dibujar la nueva flecha de orientación
    current_arrow = draw_robot_arrow(ax, robot.x, robot.y, robot.heading, length=8.0)
    
    # Trayectoria y Posición actual
    x_hist = [h[0] for h in robot.history]
    y_hist = [h[1] for h in robot.history]
    robot_path.set_data(x_hist, y_hist)
    robot_marker.set_data([robot.x], [robot.y]) 
    
    # Punto de Mira GLOBAL
    tx_local, ty_local = lane_data.lookahead_point
    cos_h = math.cos(robot.heading)
    sin_h = math.sin(robot.heading)
    dx = cos_h * tx_local - sin_h * ty_local
    dy = sin_h * tx_local + cos_h * ty_local
    target_x_global = robot.x + dx
    target_y_global = robot.y + dy
    lookahead_point_marker.set_data([target_x_global], [target_y_global])
    
    # Ajuste de vista (Zoom Fijo)
    # Fijamos los límites para ver todo el circuito de una vez
    ax.set_xlim(0, 250)
    ax.set_ylim(-50, 250)
    
    # 5. Reinicio del Circuito (Detectar si ha completado una vuelta)
    # Si el robot está cerca del punto de inicio (0, 0) y su trayectoria es larga
    if robot.x < 10 and robot.y < 10 and len(robot.history) > 50:
        print("Circuito completado. Reiniciando trayectoria visual.")
        robot.history = [(robot.x, robot.y, robot.heading)] # Reinicia la línea de trayectoria
        
    return robot_path, robot_marker, lookahead_point_marker, current_arrow

# Crear la animación
anim = FuncAnimation(fig, animate, init_func=init, frames=range(600), 
                     interval=50, blit=False, repeat=True)

plt.legend(loc='lower left')
plt.show()
import numpy as np
from pathlib import Path

# RUTAS
BASE_DIR = Path(__file__).parent.parent
CALIBRATION_DIR = BASE_DIR / "calibration" / "data"
CALIBRATION_IMAGES_DIR = CALIBRATION_DIR / "calibration_images"
# Asegurar que existan las carpetas
CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
CALIBRATION_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
# PARÁMETROS DE CALIBRACIÓN
# Configuración del tablero de ajedrez
CHESSBOARD_SIZE = (8, 5)  # (columnas, filas) de esquinas interiores
SQUARE_SIZE_MM = 27.0     # Tamaño de cada cuadro en mm (ajusta según tu impresión)

# Número mínimo de imágenes para calibración
MIN_CALIBRATION_IMAGES = 15
TARGET_CALIBRATION_IMAGES = 20
# PARÁMETROS FÍSICOS DE LA PISTA
# Medidas reales (ajustar según tu setup)
CAMERA_HEIGHT_CM = 13.0          # Altura de la cámara sobre el piso
CAMERA_TILT_DEGREES = 10.0       # Inclinación hacia adelante (positivo = hacia abajo)
TAPE_WIDTH_CM = 1.85             # Ancho de la cinta negra
LANE_WIDTH_CM = None             # Se calculará después (distancia entre centros de cintas)
# Conversión píxel → mundo real (se calculará después de calibración)
METERS_PER_PIXEL_X = None
METERS_PER_PIXEL_Y = None

# PARÁMETROS DE DETECCIÓN
# DroidCam / Resolución de cámara
CAMERA_INDEX = 0                 # Índice de la cámara (DroidCam aparece como webcam)
CAMERA_WIDTH = 640               # Ancho de captura
CAMERA_HEIGHT = 480              # Alto de captura
CAMERA_FPS = 30                  # FPS
# Threshold para detectar negro
BLACK_THRESHOLD_MIN = 0
BLACK_THRESHOLD_MAX = 75         # Valores V en HSV menores a esto son "negro"
# Sliding window parameters
WINDOW_WIDTH = 50                # Ancho de ventana de búsqueda
WINDOW_HEIGHT = None             # Se calcula automáticamente
N_WINDOWS = 9                    # Número de ventanas verticales
MIN_PIXELS = 20                  # Mínimo de píxeles para considerar válida

# PARÁMETROS DE ANÁLISIS
# Lookahead distance para path planning
LOOKAHEAD_DISTANCE_CM = 10.0     # Qué tan adelante mirar
# Suavizado temporal (para reducir jitter)

# Estimacion de ancho de carril (ajustar segun tu pista)
# Si el ancho de cinta es 1.85cm y hay 15cm entre cintas
ESTIMATED_LANE_WIDTH_CM = 15.0  # Mide tu pista real


SMOOTHING_FRAMES = 5             # Promediar últimos N frames
# Umbral de confianza
MIN_CONFIDENCE = 0.6             # Mínimo para considerar detección válida

# PARÁMETROS DE VISUALIZACIÓN
# Colores (BGR)
COLOR_LEFT_LANE = (0, 255, 0)    # Verde
COLOR_RIGHT_LANE = (255, 0, 0)   # Azul
COLOR_CENTER_LINE = (0, 255, 255)  # Amarillo
COLOR_TEXT = (255, 255, 255)      # Blanco
# Tamaños de texto
TEXT_FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.6
TEXT_THICKNESS = 2

# FUNCIONES DE CONFIGURACIÓN
def update_config(**kwargs):
    """
    Actualiza parámetros de configuración en runtime
    
    Ejemplo:
        update_config(CAMERA_HEIGHT_CM=15.0, TAPE_WIDTH_CM=2.0)
    """
    for key, value in kwargs.items():
        if key in globals():
            globals()[key] = value
        else:
            raise ValueError(f"Parámetro '{key}' no existe en configuración")

def get_config_summary():
    """Retorna un resumen de la configuración actual"""
    return {
        "Cámara": {
            "Altura (cm)": CAMERA_HEIGHT_CM,
            "Inclinación (°)": CAMERA_TILT_DEGREES,
            "Resolución": f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}",
            "FPS": CAMERA_FPS
        },
        "Pista": {
            "Ancho cinta (cm)": TAPE_WIDTH_CM,
            "Ancho carril (cm)": LANE_WIDTH_CM or "No definido"
        },
        "Detección": {
            "Threshold negro": f"{BLACK_THRESHOLD_MIN}-{BLACK_THRESHOLD_MAX}",
            "Ventanas": N_WINDOWS,
            "Min píxeles": MIN_PIXELS
        }
    }

def print_config():
    #Imprime la configuración actual de forma legible
    config = get_config_summary()
    print("\n" + "="*50)
    print("CONFIGURACIÓN DEL SISTEMA")
    print("="*50)
    for category, params in config.items():
        print(f"\n{category}:")
        for key, value in params.items():
            print(f"  {key}: {value}")
    print("\n" + "="*50 + "\n")
"""
Analizador de carriles - Calcula metricas geometricas
"""
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from analysis.lane_data import LaneData
from analysis.geometry import (
    calculate_curvature,
    calculate_radius_of_curvature,
    calculate_heading_angle,
    evaluate_poly,
    pixels_to_cm,
    calculate_lane_center,
    normalize_error
)
from config.detection_config import TAPE_WIDTH_CM, LOOKAHEAD_DISTANCE_CM

class LaneAnalyzer:
    """
    Analiza geometria de carriles detectados y calcula metricas
    """
    def __init__(self):
        # Conversion pixeles a mundo real
        # Estos valores se calibran midiendo la pista
        self.xm_per_pix = None  # metros (o cm) por pixel en x
        self.ym_per_pix = None  # metros (o cm) por pixel en y
        self.pixels_per_cm = None
        # Ancho de carril conocido (para calibracion)
        self.tape_width_cm = TAPE_WIDTH_CM
        self.lane_width_cm = None  # Se calcula despues
        # Configuracion
        self.lookahead_distance_cm = LOOKAHEAD_DISTANCE_CM
        # Centro de la imagen (posicion del robot)
        self.image_center_x = None
    
    def calibrate_scale(self, image_width: int, image_height: int, 
                       lane_width_pixels: float, lane_width_cm: float):
        """
        Calibra la escala pixeles -> cm
        Args:
            image_width: Ancho de imagen en pixeles
            image_height: Alto de imagen en pixeles
            lane_width_pixels: Ancho medido del carril en pixeles
            lane_width_cm: Ancho real del carril en cm
        """
        self.image_center_x = image_width / 2
        self.lane_width_cm = lane_width_cm
        # Calcular escala
        self.pixels_per_cm = lane_width_pixels / lane_width_cm
        # Para calculo de curvatura (usar cm en lugar de metros)
        self.xm_per_pix = 1.0 / self.pixels_per_cm / 100.0  # a metros
        self.ym_per_pix = 1.0 / self.pixels_per_cm / 100.0  # a metros
        
        print(f"Calibracion de escala:")
        print(f"  Ancho carril: {lane_width_cm:.2f} cm = {lane_width_pixels:.1f} px")
        print(f"  Escala: {self.pixels_per_cm:.2f} px/cm")
    
    def auto_calibrate_scale(self, image_width: int, image_height: int,
                            left_fit: np.ndarray, right_fit: np.ndarray):
        """
        Calibra escala automaticamente usando ancho de carril detectado
        Args:
            image_width: Ancho de imagen
            image_height: Alto de imagen
            left_fit: Polinomio carril izquierdo
            right_fit: Polinomio carril derecho
        """
        # Evaluar en la parte inferior de la imagen
        y_eval = image_height - 1
        left_x = evaluate_poly(left_fit, y_eval)
        right_x = evaluate_poly(right_fit, y_eval)
        
        lane_width_pixels = right_x - left_x
        
        # Estimar ancho real del carril
        # Si conocemos el ancho de la cinta, podemos estimar el ancho del carril
        # Asumiendo que el carril es aprox 3-4 veces el ancho de la cinta
        estimated_lane_width_cm = self.tape_width_cm * 8  # Ajustar segun tu pista
        
        self.calibrate_scale(image_width, image_height, 
                           lane_width_pixels, estimated_lane_width_cm)
    
    def analyze(self, left_fit: np.ndarray, right_fit: np.ndarray,
               image_shape: tuple) -> LaneData:
        """
        Analiza carriles y calcula todas las metricas
        Args:
            left_fit: Coeficientes polinomio izquierdo [a, b, c]
            right_fit: Coeficientes polinomio derecho [a, b, c]
            image_shape: (height, width) de la imagen
        Returns:
            LaneData con todas las metricas calculadas
        """
        height, width = image_shape[:2] 
        # Auto-calibrar si no esta calibrado
        if self.pixels_per_cm is None:
            self.auto_calibrate_scale(width, height, left_fit, right_fit)
        
        # Crear objeto de datos
        data = LaneData()
        data.detected = True
        data.left_fit = left_fit
        data.right_fit = right_fit
        # Punto de evaluacion (parte inferior = posicion actual del robot)
        y_eval = height - 1
        # Posiciones x de los carriles en y_eval
        left_x = evaluate_poly(left_fit, y_eval)
        right_x = evaluate_poly(right_fit, y_eval)
        # 1. Error lateral
        lane_center_x = calculate_lane_center(left_x, right_x)
        error_pixels = self.image_center_x - lane_center_x
        data.lateral_error_cm = pixels_to_cm(error_pixels, self.pixels_per_cm)
        # Normalizar error (asumiendo que medio ancho de carril es el maximo)
        max_error_cm = self.lane_width_cm / 2
        data.lateral_error_normalized = normalize_error(data.lateral_error_cm, max_error_cm)
        # 2. Angulo de heading
        # Promedio de ambos carriles
        left_angle = calculate_heading_angle(left_fit, y_eval)
        right_angle = calculate_heading_angle(right_fit, y_eval)
        data.heading_angle_deg = (left_angle + right_angle) / 2.0
        # 3. Curvatura
        data.left_curvature = calculate_curvature(left_fit, y_eval, 
                                                  self.ym_per_pix, self.xm_per_pix)
        data.right_curvature = calculate_curvature(right_fit, y_eval,
                                                   self.ym_per_pix, self.xm_per_pix)
        data.average_curvature = (data.left_curvature + data.right_curvature) / 2.0
        
        # 4. Radio de curvatura
        data.radius_of_curvature_cm = calculate_radius_of_curvature(data.average_curvature) * 100
        # 5. Distancias a bordes
        robot_x = self.image_center_x
        data.distance_to_left_cm = pixels_to_cm(robot_x - left_x, self.pixels_per_cm)
        data.distance_to_right_cm = pixels_to_cm(right_x - robot_x, self.pixels_per_cm)
        # 6. Ancho del carril
        lane_width_pixels = right_x - left_x
        data.lane_width_cm = pixels_to_cm(lane_width_pixels, self.pixels_per_cm)
        # 7. Lookahead point
        # Punto adelante para path planning
        lookahead_y = max(0, y_eval - int(self.lookahead_distance_cm * self.pixels_per_cm))
        lookahead_left_x = evaluate_poly(left_fit, lookahead_y)
        lookahead_right_x = evaluate_poly(right_fit, lookahead_y)
        lookahead_center_x = calculate_lane_center(lookahead_left_x, lookahead_right_x)
        
        data.lookahead_point_px = (int(lookahead_center_x), int(lookahead_y))
        
        # Convertir a coordenadas relativas al robot (cm)
        lookahead_error_px = lookahead_center_x - self.image_center_x
        lookahead_error_cm = pixels_to_cm(lookahead_error_px, self.pixels_per_cm)
        data.lookahead_point_cm = (lookahead_error_cm, self.lookahead_distance_cm)
        
        # 8. Confianza (placeholder - se puede mejorar)
        # Basado en ancho de carril razonable
        expected_width = self.lane_width_cm
        width_diff = abs(data.lane_width_cm - expected_width)
        data.confidence = max(0.0, 1.0 - (width_diff / expected_width))
        
        return data
    
    def update_lookahead_distance(self, distance_cm: float):
        """
        Actualiza la distancia de lookahead
        Args:
            distance_cm: Nueva distancia en cm
        """
        self.lookahead_distance_cm = distance_cm
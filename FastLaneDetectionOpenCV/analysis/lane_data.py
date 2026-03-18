"""
Estructura de datos para informacion de carriles
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class LaneData:
    """
    Contiene toda la informacion geometrica de los carriles detectados
    Todos los valores en unidades reales (cm, grados)
    """
    # Estado de deteccion
    detected: bool = False
    confidence: float = 0.0
    # Posicionamiento del robot
    lateral_error_cm: float = 0.0           # Desviacion del centro (+derecha, -izquierda)
    lateral_error_normalized: float = 0.0   # Error normalizado [-1, 1]
    heading_angle_deg: float = 0.0          # Angulo respecto al carril
    # Geometria del carril
    left_curvature: float = 0.0             # Curvatura carril izquierdo (1/cm)
    right_curvature: float = 0.0            # Curvatura carril derecho (1/cm)
    average_curvature: float = 0.0          # Curvatura promedio
    radius_of_curvature_cm: float = 0.0     # Radio de curvatura
    # Distancias
    distance_to_left_cm: float = 0.0        # Distancia al carril izquierdo
    distance_to_right_cm: float = 0.0       # Distancia al carril derecho
    lane_width_cm: float = 0.0              # Ancho del carril
    # Lookahead para path planning
    lookahead_point_px: Optional[tuple] = None      # Punto adelante en pixeles (x, y)
    lookahead_point_cm: Optional[tuple] = None      # Punto adelante en cm (x, y)
    lookahead_distance_cm: float = 10.0             # Distancia de lookahead
    # Coeficientes de polinomios (para visualizacion/debug)
    left_fit: Optional[np.ndarray] = None
    right_fit: Optional[np.ndarray] = None
    
    def __str__(self) -> str:
        """Representacion en string para debug"""
        if not self.detected:
            return "LaneData: NO DETECTION"
        
        return f"""LaneData:
  Lateral Error: {self.lateral_error_cm:+.2f} cm ({self.lateral_error_normalized:+.3f})
  Heading Angle: {self.heading_angle_deg:+.2f} deg
  Curvature: {self.average_curvature:.6f} (1/cm)
  Radius: {self.radius_of_curvature_cm:.1f} cm
  Lane Width: {self.lane_width_cm:.2f} cm
  Distance L/R: {self.distance_to_left_cm:.2f} / {self.distance_to_right_cm:.2f} cm
  Confidence: {self.confidence:.2f}"""
    
    def to_dict(self) -> dict:
        """Convierte a diccionario para serializar"""
        return {
            'detected': self.detected,
            'confidence': self.confidence,
            'lateral_error_cm': self.lateral_error_cm,
            'lateral_error_normalized': self.lateral_error_normalized,
            'heading_angle_deg': self.heading_angle_deg,
            'left_curvature': self.left_curvature,
            'right_curvature': self.right_curvature,
            'average_curvature': self.average_curvature,
            'radius_of_curvature_cm': self.radius_of_curvature_cm,
            'distance_to_left_cm': self.distance_to_left_cm,
            'distance_to_right_cm': self.distance_to_right_cm,
            'lane_width_cm': self.lane_width_cm,
            'lookahead_distance_cm': self.lookahead_distance_cm
        }
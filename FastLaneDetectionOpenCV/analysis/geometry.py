"""
Funciones matematicas para calculos geometricos
"""
import numpy as np
from typing import Tuple

def calculate_curvature(fit: np.ndarray, y_eval: float, ym_per_pix: float, xm_per_pix: float) -> float:
    """
    Calcula la curvatura de un polinomio en un punto
    Formula: curvature = |d2x/dy2| / (1 + (dx/dy)^2)^(3/2)
    Args:
        fit: Coeficientes del polinomio [a, b, c] donde x = ay^2 + by + c
        y_eval: Punto y donde evaluar (en pixeles)
        ym_per_pix: Metros por pixel en y
        xm_per_pix: Metros por pixel en x
    Returns:
        Curvatura en 1/metros (o 1/cm si usas cm)
    """
    # Convertir coeficientes a mundo real
    fit_cr = np.array([
        fit[0] * xm_per_pix / (ym_per_pix ** 2),
        fit[1] * xm_per_pix / ym_per_pix,
        fit[2] * xm_per_pix
    ])
    
    # Evaluar en y
    y_eval_real = y_eval * ym_per_pix
    # Primera derivada: dx/dy = 2ay + b
    dx_dy = 2 * fit_cr[0] * y_eval_real + fit_cr[1]
    # Segunda derivada: d2x/dy2 = 2a
    d2x_dy2 = 2 * fit_cr[0]
    # Curvatura
    curvature = d2x_dy2 / ((1 + dx_dy ** 2) ** 1.5)
    
    return curvature

def calculate_radius_of_curvature(curvature: float) -> float:
    """
    Calcula el radio de curvatura
    Args:
        curvature: Curvatura (1/metros o 1/cm) 
    Returns:
        Radio de curvatura (metros o cm)
    """
    if abs(curvature) < 1e-6:
        return float('inf')  # Linea recta
    
    return 1.0 / abs(curvature)

def calculate_heading_angle(fit: np.ndarray, y_eval: float) -> float:
    """
    Calcula el angulo de heading en un punto del polinomio
    Args:
        fit: Coeficientes del polinomio [a, b, c]
        y_eval: Punto y donde evaluar
    Returns:
        Angulo en grados (positivo = gira a la derecha)
    """
    # Primera derivada: dx/dy = 2ay + b
    dx_dy = 2 * fit[0] * y_eval + fit[1]
    # Angulo respecto a la vertical (y hacia abajo)
    angle_rad = np.arctan(dx_dy)
    angle_deg = np.degrees(angle_rad)
    return angle_deg

def evaluate_poly(fit: np.ndarray, y: float) -> float:
    """
    Evalua un polinomio en un punto y
    Args:
        fit: Coeficientes [a, b, c]
        y: Punto y
    Returns:
        Valor x = ay^2 + by + c
    """
    return fit[0] * y**2 + fit[1] * y + fit[2]

def pixels_to_cm(pixels: float, pixels_per_cm: float) -> float:
    """
    Convierte pixeles a centimetros
    Args:
        pixels: Distancia en pixeles
        pixels_per_cm: Escala (pixeles por cm) 
    Returns:
        Distancia en cm
    """
    return pixels / pixels_per_cm

def cm_to_pixels(cm: float, pixels_per_cm: float) -> float:
    """
    Convierte centimetros a pixeles
    Args:
        cm: Distancia en cm
        pixels_per_cm: Escala (pixeles por cm)   
    Returns:
        Distancia en pixeles
    """
    return cm * pixels_per_cm

def calculate_lane_center(left_x: float, right_x: float) -> float:
    """
    Calcula el centro del carril
    Args:
        left_x: Posicion x del carril izquierdo
        right_x: Posicion x del carril derecho 
    Returns:
        Posicion x del centro
    """
    return (left_x + right_x) / 2.0

def normalize_error(error: float, max_error: float) -> float:
    """
    Normaliza el error a rango [-1, 1]
    Args:
        error: Error en unidades reales
        max_error: Error maximo esperado
    Returns:
        Error normalizado [-1, 1]
    """
    normalized = error / max_error
    return np.clip(normalized, -1.0, 1.0)
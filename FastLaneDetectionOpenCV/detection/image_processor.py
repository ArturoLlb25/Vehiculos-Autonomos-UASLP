"""
Preprocesamiento de imagenes para deteccion de carriles
Incluye threshold, reduccion de ruido, etc.
"""

import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from config.detection_config import BLACK_THRESHOLD_MAX

class ImageProcessor:
    """
    Procesa imagenes para detectar carriles negros sobre fondo blanco
    """
    
    def __init__(self):
        self.black_threshold = BLACK_THRESHOLD_MAX
    
    def detect_black_lanes(self, image: np.ndarray) -> np.ndarray:
        """
        Detecta pixeles negros (cinta negra) en la imagen
        
        Args:
            image: Imagen BGR
            
        Returns:
            Mascara binaria (255 = negro detectado, 0 = fondo)
        """
        # Convertir a HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Extraer canal V (Value/Brightness)
        v_channel = hsv[:, :, 2]
        
        # Threshold: valores bajos de V son negro
        _, binary = cv2.threshold(v_channel, self.black_threshold, 255, cv2.THRESH_BINARY_INV)
        
        return binary
    
    def reduce_noise(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Reduce ruido en imagen binaria usando operaciones morfologicas
        
        Args:
            binary_image: Imagen binaria
            
        Returns:
            Imagen limpia
        """
        # Kernel para operaciones morfologicas
        kernel = np.ones((5, 5), np.uint8)
        
        # Closing: eliminar pequeños huecos negros
        closing = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
        
        # Opening: eliminar ruido blanco
        opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel)
        
        return opening
    
    def apply_roi_mask(self, image: np.ndarray, vertices: np.ndarray) -> np.ndarray:
        """
        Aplica una mascara de region de interes (ROI)
        
        Args:
            image: Imagen a enmascarar
            vertices: Array de vertices del poligono [[x1,y1], [x2,y2], ...]
            
        Returns:
            Imagen enmascarada
        """
        mask = np.zeros_like(image)
        cv2.fillPoly(mask, [vertices], 255)
        masked = cv2.bitwise_and(image, mask)
        return masked
    
    def get_default_roi(self, image_shape: tuple) -> np.ndarray:
        """
        Genera un ROI por defecto (trapecio en parte inferior)
        
        Args:
            image_shape: (height, width) de la imagen
            
        Returns:
            Array de vertices del ROI
        """
        height, width = image_shape[:2]
        
        # Trapecio enfocado en la parte inferior
        vertices = np.array([
            [int(width * 0.1), height],              # Bottom-left
            [int(width * 0.2), int(height * 0.6)],   # Top-left
            [int(width * 0.8), int(height * 0.6)],   # Top-right
            [int(width * 0.9), height]               # Bottom-right
        ], dtype=np.int32)
        
        return vertices
    
    def process_image(self, image: np.ndarray, apply_roi: bool = True) -> np.ndarray:
        """
        Pipeline completo de preprocesamiento
        
        Args:
            image: Imagen BGR original
            apply_roi: Si aplicar mascara ROI
            
        Returns:
            Imagen binaria procesada
        """
        # Detectar negro
        binary = self.detect_black_lanes(image)
        
        # Reducir ruido
        clean = self.reduce_noise(binary)
        
        # Aplicar ROI si se solicita
        if apply_roi:
            roi_vertices = self.get_default_roi(image.shape)
            clean = self.apply_roi_mask(clean, roi_vertices)
        
        return clean
    
    def visualize_processing_steps(self, image: np.ndarray) -> dict:
        """
        Muestra cada paso del procesamiento para debug
        
        Args:
            image: Imagen original
            
        Returns:
            Diccionario con cada paso
        """
        steps = {}
        
        # Original
        steps['original'] = image
        
        # HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        steps['hsv'] = hsv
        
        # Canal V
        steps['v_channel'] = hsv[:, :, 2]
        
        # Binary
        binary = self.detect_black_lanes(image)
        steps['binary'] = binary
        
        # Noise reduction
        clean = self.reduce_noise(binary)
        steps['clean'] = clean
        
        # ROI
        roi_vertices = self.get_default_roi(image.shape)
        roi_mask = self.apply_roi_mask(clean, roi_vertices)
        steps['roi'] = roi_mask
        
        return steps
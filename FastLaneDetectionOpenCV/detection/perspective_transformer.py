"""
Transformacion de perspectiva para obtener bird's eye view
"""

import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

class PerspectiveTransformer:
    """
    Transforma la imagen a vista de pajaro (bird's eye view)
    """
    
    def __init__(self):
        self.M = None          # Matriz de transformacion
        self.Minv = None       # Matriz inversa
        self.src_points = None # Puntos origen
        self.dst_points = None # Puntos destino
    
    def set_transform_points(self, src: np.ndarray, dst: np.ndarray):
        """
        Define los puntos para la transformacion de perspectiva
        
        Args:
            src: 4 puntos de origen [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            dst: 4 puntos de destino [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        """
        self.src_points = src.astype(np.float32)
        self.dst_points = dst.astype(np.float32)
        
        # Calcular matrices de transformacion
        self.M = cv2.getPerspectiveTransform(self.src_points, self.dst_points)
        self.Minv = cv2.getPerspectiveTransform(self.dst_points, self.src_points)
    
    def auto_set_transform(self, image_shape: tuple):
        """
        Define puntos de transformacion automaticamente
        
        Args:
            image_shape: (height, width) de la imagen
        """
        height, width = image_shape[:2]
        
        # Puntos de origen (trapecio en la imagen original)
        src = np.array([
            [int(width * 0.35), int(height * 0.65)],  # Top-left
            [int(width * 0.65), int(height * 0.65)],  # Top-right
            [int(width * 0.85), height],              # Bottom-right
            [int(width * 0.15), height]               # Bottom-left
        ])
        
        # Puntos de destino (rectangulo en vista de pajaro)
        dst = np.array([
            [int(width * 0.25), 0],                   # Top-left
            [int(width * 0.75), 0],                   # Top-right
            [int(width * 0.75), height],              # Bottom-right
            [int(width * 0.25), height]               # Bottom-left
        ])
        
        self.set_transform_points(src, dst)
    
    def warp(self, image: np.ndarray) -> np.ndarray:
        """
        Transforma imagen a bird's eye view
        
        Args:
            image: Imagen original
            
        Returns:
            Imagen transformada
        """
        if self.M is None:
            raise ValueError("Primero debes definir los puntos de transformacion con set_transform_points()")
        
        height, width = image.shape[:2]
        warped = cv2.warpPerspective(image, self.M, (width, height), flags=cv2.INTER_LINEAR)
        
        return warped
    
    def unwarp(self, warped_image: np.ndarray) -> np.ndarray:
        """
        Transforma de vuelta a perspectiva original
        
        Args:
            warped_image: Imagen en bird's eye view
            
        Returns:
            Imagen en perspectiva original
        """
        if self.Minv is None:
            raise ValueError("Primero debes definir los puntos de transformacion")
        
        height, width = warped_image.shape[:2]
        unwarped = cv2.warpPerspective(warped_image, self.Minv, (width, height), flags=cv2.INTER_LINEAR)
        
        return unwarped
    
    def transform_point(self, point: tuple) -> tuple:
        """
        Transforma un punto de coordenadas originales a bird's eye view
        
        Args:
            point: (x, y) en imagen original
            
        Returns:
            (x, y) en bird's eye view
        """
        if self.M is None:
            return point
        
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.M)
        return (int(transformed[0][0][0]), int(transformed[0][0][1]))
    
    def inverse_transform_point(self, point: tuple) -> tuple:
        """
        Transforma un punto de bird's eye view a coordenadas originales
        
        Args:
            point: (x, y) en bird's eye view
            
        Returns:
            (x, y) en imagen original
        """
        if self.Minv is None:
            return point
        
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.Minv)
        return (int(transformed[0][0][0]), int(transformed[0][0][1]))
    
    def draw_transform_region(self, image: np.ndarray) -> np.ndarray:
        """
        Dibuja la region que sera transformada
        
        Args:
            image: Imagen original
            
        Returns:
            Imagen con region dibujada
        """
        if self.src_points is None:
            return image
        
        output = image.copy()
        
        # Dibujar poligono de origen
        pts = self.src_points.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(output, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        
        # Dibujar puntos
        for pt in self.src_points:
            cv2.circle(output, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)
        
        return output
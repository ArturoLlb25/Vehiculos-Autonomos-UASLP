"""
Módulo de calibración de cámara
Corrige la distorsión de la lente para mediciones precisas
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
from typing import Tuple, Optional, List
import sys

# Agregar el directorio raíz al path
sys.path.append(str(Path(__file__).parent.parent))

from config.detection_config import (
    CHESSBOARD_SIZE,
    SQUARE_SIZE_MM,
    CALIBRATION_DIR,
    CALIBRATION_IMAGES_DIR,
    MIN_CALIBRATION_IMAGES
)

class CameraCalibrator:
    """
    Calibra la cámara usando un patrón de tablero de ajedrez
    """
    
    def __init__(self):
        self.chessboard_size = CHESSBOARD_SIZE
        self.square_size = SQUARE_SIZE_MM / 1000.0  # Convertir a metros
        
        # Archivos de salida
        self.camera_matrix_file = CALIBRATION_DIR / "camera_matrix.pkl"
        self.dist_coeffs_file = CALIBRATION_DIR / "dist_coeffs.pkl"
        
        # Preparar puntos del objeto (coordenadas 3D del tablero)
        self.objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 
                                     0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
        self.objp *= self.square_size
        
        # Almacenar puntos encontrados
        self.objpoints = []  # Puntos 3D en el mundo real
        self.imgpoints = []  # Puntos 2D en la imagen
        
        # Matriz de cámara y coeficientes de distorsión
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        
    def find_chessboard_corners(self, image: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Busca esquinas del tablero de ajedrez en una imagen
        
        Args:
            image: Imagen en formato BGR
            
        Returns:
            (encontrado, esquinas): True si encontró el patrón, array de esquinas
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Buscar esquinas del tablero
        ret, corners = cv2.findChessboardCorners(
            gray, 
            self.chessboard_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        
        if ret:
            # Refinar posición de esquinas
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return True, corners_refined
        
        return False, None
    
    def add_calibration_image(self, image: np.ndarray) -> bool:
        """
        Agrega una imagen para calibración
        
        Args:
            image: Imagen en formato BGR
            
        Returns:
            True si se encontró el patrón y se agregó
        """
        ret, corners = self.find_chessboard_corners(image)
        
        if ret:
            self.objpoints.append(self.objp)
            self.imgpoints.append(corners)
            return True
        
        return False
    
    def calibrate(self, image_size: Tuple[int, int]) -> bool:
        """
        Realiza la calibración con las imágenes agregadas
        
        Args:
            image_size: (ancho, alto) de las imágenes
            
        Returns:
            True si la calibración fue exitosa
        """
        if len(self.objpoints) < MIN_CALIBRATION_IMAGES:
            print(f" Necesitas al menos {MIN_CALIBRATION_IMAGES} imágenes válidas")
            print(f"   Actualmente tienes: {len(self.objpoints)}")
            return False
        
        print(f"\n Calibrando con {len(self.objpoints)} imágenes...")
        
        ret, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs = cv2.calibrateCamera(
            self.objpoints,
            self.imgpoints,
            image_size,
            None,
            None
        )
        
        if ret:
            print(" Calibración exitosa")
            
            # Calcular error de reproyección
            mean_error = self.calculate_reprojection_error()
            print(f" Error de reproyección: {mean_error:.4f} píxeles")
            
            if mean_error < 1.0:
                print(" Excelente calibración (error < 1 píxel)")
            elif mean_error < 2.0:
                print(" Buena calibración (error < 2 píxeles)")
            else:
                print("  Calibración aceptable pero podría mejorar")
            
            return True
        else:
            print(" Error en la calibración")
            return False
    
    def calculate_reprojection_error(self) -> float:
        """
        Calcula el error promedio de reproyección
        
        Returns:
            Error promedio en píxeles
        """
        total_error = 0
        
        for i in range(len(self.objpoints)):
            imgpoints2, _ = cv2.projectPoints(
                self.objpoints[i],
                self.rvecs[i],
                self.tvecs[i],
                self.camera_matrix,
                self.dist_coeffs
            )
            error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            total_error += error
        
        return total_error / len(self.objpoints)
    
    def save_calibration(self) -> bool:
        """
        Guarda los parámetros de calibración en archivos
        
        Returns:
            True si se guardó exitosamente
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print(" No hay calibración para guardar")
            return False
        
        try:
            # Guardar matriz de cámara
            with open(self.camera_matrix_file, 'wb') as f:
                pickle.dump(self.camera_matrix, f)
            
            # Guardar coeficientes de distorsión
            with open(self.dist_coeffs_file, 'wb') as f:
                pickle.dump(self.dist_coeffs, f)
            
            print(f"\n Calibración guardada:")
            print(f"    {self.camera_matrix_file}")
            print(f"    {self.dist_coeffs_file}")
            
            return True
            
        except Exception as e:
            print(f" Error al guardar calibración: {e}")
            return False
    
    def load_calibration(self) -> bool:
        """
        Carga parámetros de calibración desde archivos
        
        Returns:
            True si se cargó exitosamente
        """
        try:
            # Cargar matriz de cámara
            with open(self.camera_matrix_file, 'rb') as f:
                self.camera_matrix = pickle.load(f)
            
            # Cargar coeficientes de distorsión
            with open(self.dist_coeffs_file, 'rb') as f:
                self.dist_coeffs = pickle.load(f)
            
            print(" Calibración cargada exitosamente")
            return True
            
        except FileNotFoundError:
            print("  No se encontraron archivos de calibración")
            return False
        except Exception as e:
            print(f" Error al cargar calibración: {e}")
            return False
    
    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """
        Corrige la distorsión de una imagen
        
        Args:
            image: Imagen distorsionada
            
        Returns:
            Imagen sin distorsión
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("  No hay calibración cargada, retornando imagen original")
            return image
        
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs, None, self.camera_matrix)
    
    def get_optimal_camera_matrix(self, image_size: Tuple[int, int], alpha: float = 1.0):
        """
        Obtiene la matriz de cámara óptima para undistort
        
        Args:
            image_size: (ancho, alto) de la imagen
            alpha: 0 = recortar todo, 1 = mantener todos los píxeles
            
        Returns:
            nueva matriz de cámara, ROI
        """
        if self.camera_matrix is None:
            return None, None
        
        return cv2.getOptimalNewCameraMatrix(
            self.camera_matrix,
            self.dist_coeffs,
            image_size,
            alpha,
            image_size
        )
    
    def print_calibration_info(self):
        """Imprime información de la calibración actual"""
        if self.camera_matrix is None:
            print(" No hay calibración cargada")
            return
        
        print("\n" + "="*50)
        print("INFORMACIÓN DE CALIBRACIÓN")
        print("="*50)
        print("\n Matriz de Cámara:")
        print(self.camera_matrix)
        print("\n Coeficientes de Distorsión:")
        print(self.dist_coeffs)
        print("\n Focal Length:")
        print(f"   fx: {self.camera_matrix[0, 0]:.2f}")
        print(f"   fy: {self.camera_matrix[1, 1]:.2f}")
        print("\n Centro Óptico:")
        print(f"   cx: {self.camera_matrix[0, 2]:.2f}")
        print(f"   cy: {self.camera_matrix[1, 2]:.2f}")
        print("\n" + "="*50 + "\n")
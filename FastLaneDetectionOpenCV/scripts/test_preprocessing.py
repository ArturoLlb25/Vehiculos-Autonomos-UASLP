"""
Script de prueba para ver el preprocesamiento en accion
"""

import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from detection.image_processor import ImageProcessor
from detection.perspective_transformer import PerspectiveTransformer
from calibration.camera_calibrator import CameraCalibrator
from config.detection_config import CAMERA_INDEX

def main():
    print("="*70)
    print("   TEST: PREPROCESAMIENTO Y PERSPECTIVE TRANSFORM")
    print("="*70)
    print()
    print("Controles:")
    print("  'q' - Salir")
    print("  't' - Ajustar threshold (usar +/- en teclado)")
    print("  'r' - Toggle ROI")
    print("  'p' - Toggle perspective transform")
    print()
    
    # Inicializar modulos
    calibrator = CameraCalibrator()
    processor = ImageProcessor()
    transformer = PerspectiveTransformer()
    
    # Cargar calibracion
    if calibrator.load_calibration():
        print("Calibracion cargada")
    else:
        print("ADVERTENCIA: No se cargo calibracion, usando imagen sin corregir")
    
    # Abrir camara
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la camara")
        return
    
    print("Camara abierta")
    print()
    
    # Estados
    apply_roi = True
    apply_perspective = False
    threshold_value = processor.black_threshold
    
    # Ventanas
    cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Binary", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Processed", cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Corregir distorsion
        undistorted = calibrator.undistort_image(frame)
        
        # Configurar transformer si no esta configurado
        if transformer.M is None:
            transformer.auto_set_transform(undistorted.shape)
        
        # Procesar imagen
        binary = processor.process_image(undistorted, apply_roi=apply_roi)
        
        # Aplicar perspective transform si esta activado
        if apply_perspective:
            processed = transformer.warp(binary)
            
            # Colorear para visualizacion
            processed_color = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            processed_color[processed > 0] = [0, 255, 0]
        else:
            processed = binary
            processed_color = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        
        # Dibujar informacion
        info_text = [
            f"Threshold: {threshold_value}",
            f"ROI: {'ON' if apply_roi else 'OFF'}",
            f"Perspective: {'ON' if apply_perspective else 'OFF'}"
        ]
        
        for i, text in enumerate(info_text):
            cv2.putText(undistorted, text, (10, 30 + i*30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Mostrar
        cv2.imshow("Original", undistorted)
        cv2.imshow("Binary", binary)
        cv2.imshow("Processed", processed_color)
        
        # Controles
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('r'):
            apply_roi = not apply_roi
            print(f"ROI: {'ON' if apply_roi else 'OFF'}")
        elif key == ord('p'):
            apply_perspective = not apply_perspective
            print(f"Perspective: {'ON' if apply_perspective else 'OFF'}")
        elif key == ord('+') or key == ord('='):
            threshold_value = min(100, threshold_value + 5)
            processor.black_threshold = threshold_value
            print(f"Threshold: {threshold_value}")
        elif key == ord('-') or key == ord('_'):
            threshold_value = max(10, threshold_value - 5)
            processor.black_threshold = threshold_value
            print(f"Threshold: {threshold_value}")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
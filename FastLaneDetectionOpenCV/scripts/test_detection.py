"""
Script de prueba para deteccion completa de carriles
"""

import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from detection.lane_detector import LaneDetector
from config.detection_config import CAMERA_INDEX

def main():
    print("="*70)
    print("   TEST: DETECCION COMPLETA DE CARRILES")
    print("="*70)
    print()
    print("Controles:")
    print("  'q' - Salir")
    print("  'd' - Toggle debug views")
    print("  'v' - Toggle visualization")
    print()
    
    # Inicializar detector
    detector = LaneDetector()
    
    # Abrir camara
    cap = cv2.VideoCapture(CAMERA_INDEX)
    #cap = cv2.VideoCapture('video.mp4')

    if not cap.isOpened():
        print("Error: No se pudo abrir la camara")
        return
    
    print("Camara abierta")
    print()
    
    # Estados
    show_debug = True
    show_visualization = True
    
    # Ventanas
    cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)
    if show_debug:
        cv2.namedWindow("Binary", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Warped", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Lane Search", cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Procesar frame
        result = detector.process_frame(frame, visualize=True)
        
        # Mostrar original
        cv2.imshow("Original", frame)
        
        # Mostrar deteccion
        if result['detected'] and show_visualization:
            cv2.imshow("Detection", result['visualization'])
        else:
            # Si no se detecto, mostrar original
            no_detection = frame.copy()
            cv2.putText(no_detection, "NO DETECTION", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Detection", no_detection)
        
        # Mostrar debug views
        if show_debug and result['detected']:
            if 'binary' in result['debug_images']:
                cv2.imshow("Binary", result['debug_images']['binary'])
            if 'warped' in result['debug_images']:
                cv2.imshow("Warped", result['debug_images']['warped'])
            if 'lane_search' in result['debug_images']:
                cv2.imshow("Lane Search", result['debug_images']['lane_search'])
        
        # Controles
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('d'):
            show_debug = not show_debug
            if not show_debug:
                cv2.destroyWindow("Binary")
                cv2.destroyWindow("Warped")
                cv2.destroyWindow("Lane Search")
            print(f"Debug views: {'ON' if show_debug else 'OFF'}")
        elif key == ord('v'):
            show_visualization = not show_visualization
            print(f"Visualization: {'ON' if show_visualization else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
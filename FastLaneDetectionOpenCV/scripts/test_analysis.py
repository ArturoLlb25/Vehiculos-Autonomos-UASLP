"""
Script de prueba completo con analisis geometrico
Muestra todas las metricas en tiempo real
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
    print("   TEST: ANALISIS GEOMETRICO COMPLETO")
    print("="*70)
    print()
    print("Controles:")
    print("  'q' - Salir")
    print("  'd' - Toggle debug views")
    print("  'p' - Imprimir datos actuales")
    print("  'c' - Calibrar escala (mide ancho de carril)")
    print("  '+/-' - Ajustar lookahead distance")
    print()
    
    # Inicializar detector
    detector = LaneDetector()
    
    # Abrir camara
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la camara")
        return
    
    print("Camara abierta")
    print()
    
    # Estados
    show_debug = False
    
    # Ventanas
    cv2.namedWindow("Lane Detection + Analysis", cv2.WINDOW_NORMAL)
    
    # Contador de frames
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Procesar frame
        result = detector.process_frame(frame, visualize=True)
        
        # Mostrar resultado
        if result['detected']:
            cv2.imshow("Lane Detection + Analysis", result['visualization'])
            
            # Imprimir datos cada 30 frames
            if frame_count % 30 == 0:
                print(f"\nFrame {frame_count}:")
                print(result['lane_data'])
        else:
            # No detection
            no_detection = frame.copy()
            cv2.putText(no_detection, "NO DETECTION", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            cv2.imshow("Lane Detection + Analysis", no_detection)
        
        # Mostrar debug si esta activado
        if show_debug and result['detected']:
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
                try:
                    cv2.destroyWindow("Warped")
                    cv2.destroyWindow("Lane Search")
                except:
                    pass
            print(f"Debug views: {'ON' if show_debug else 'OFF'}")
        elif key == ord('p'):
            if result['detected']:
                print("\n" + "="*70)
                print("DATOS ACTUALES:")
                print("="*70)
                print(result['lane_data'])
                print("\nDiccionario completo:")
                for k, v in result['lane_data'].to_dict().items():
                    print(f"  {k}: {v}")
                print("="*70)
        elif key == ord('c'):
            if result['detected']:
                # Recalibrar escala
                print("\nRecalibrando escala...")
                h, w = frame.shape[:2]
                detector.analyzer.auto_calibrate_scale(
                    w, h,
                    result['left_fit'],
                    result['right_fit']
                )
        elif key == ord('+') or key == ord('='):
            current = detector.analyzer.lookahead_distance_cm
            new_distance = min(30, current + 2)
            detector.analyzer.update_lookahead_distance(new_distance)
            print(f"Lookahead distance: {new_distance:.1f} cm")
        elif key == ord('-') or key == ord('_'):
            current = detector.analyzer.lookahead_distance_cm
            new_distance = max(5, current - 2)
            detector.analyzer.update_lookahead_distance(new_distance)
            print(f"Lookahead distance: {new_distance:.1f} cm")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\nTest finalizado")

if __name__ == "__main__":
    main()
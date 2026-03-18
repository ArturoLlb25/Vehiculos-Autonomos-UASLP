"""
Script para medir el ancho del carril en tu pista
Usa esto para calibrar la escala correctamente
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
    print("   MEDICION DE ANCHO DE CARRIL")
    print("="*70)
    print()
    print("Instrucciones:")
    print("1. Coloca el robot viendo un tramo RECTO de la pista")
    print("2. Mide con una regla el ancho REAL entre los centros de las cintas")
    print("3. Presiona 'c' para capturar")
    print("4. Ingresa el ancho real medido")
    print()
    print("Controles:")
    print("  'c' - Capturar medicion")
    print("  'q' - Salir")
    print()
    
    detector = LaneDetector()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la camara")
        return
    
    cv2.namedWindow("Medicion", cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        result = detector.process_frame(frame, visualize=False)
        
        display = frame.copy()
        
        if result['detected']:
            # Calcular ancho en pixeles
            h, w = frame.shape[:2]
            y_eval = h - 1
            
            left_x = result['left_fit'][0] * y_eval**2 + \
                    result['left_fit'][1] * y_eval + result['left_fit'][2]
            right_x = result['right_fit'][0] * y_eval**2 + \
                     result['right_fit'][1] * y_eval + result['right_fit'][2]
            
            lane_width_px = right_x - left_x
            
            # Dibujar linea de medicion
            cv2.line(display, (int(left_x), y_eval), (int(right_x), y_eval),
                    (0, 255, 0), 3)
            cv2.circle(display, (int(left_x), y_eval), 8, (255, 0, 0), -1)
            cv2.circle(display, (int(right_x), y_eval), 8, (0, 0, 255), -1)
            
            # Mostrar ancho en pixeles
            cv2.putText(display, f"Ancho: {lane_width_px:.1f} px",
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, "Presiona 'c' para capturar",
                       (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            cv2.putText(display, "ESPERANDO DETECCION...",
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Medicion", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c') and result['detected']:
            print("\n" + "="*70)
            print(f"Ancho detectado: {lane_width_px:.1f} pixeles")
            print()
            
            # Pedir ancho real
            try:
                real_width = float(input("Ingresa el ancho REAL medido con regla (en cm): "))
                
                # Calcular escala
                pixels_per_cm = lane_width_px / real_width
                
                print()
                print("RESULTADO:")
                print(f"  Ancho en pixeles: {lane_width_px:.1f} px")
                print(f"  Ancho real: {real_width:.2f} cm")
                print(f"  Escala: {pixels_per_cm:.2f} px/cm")
                print()
                print("Actualiza config/detection_config.py:")
                print(f"  ESTIMATED_LANE_WIDTH_CM = {real_width:.2f}")
                print("="*70)
                
            except ValueError:
                print("Valor invalido")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
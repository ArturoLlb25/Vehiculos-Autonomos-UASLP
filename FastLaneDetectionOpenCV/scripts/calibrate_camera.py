"""
Script interactivo para calibrar la cámara usando DroidCam
Captura múltiples imágenes del tablero de ajedrez desde diferentes ángulos
"""

import cv2
import numpy as np
import sys
from pathlib import Path

# Agregar el directorio raíz al path
sys.path.append(str(Path(__file__).parent.parent))

from calibration.camera_calibrator import CameraCalibrator
from config.detection_config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CALIBRATION_IMAGES_DIR,
    TARGET_CALIBRATION_IMAGES,
    CHESSBOARD_SIZE
)

def main():
    """Función principal de calibración"""
    
    print("="*70)
    print("   CALIBRACIÓN DE CÁMARA PARA ROBOT LEGO EV3")
    print("="*70)
    print()
    print("INSTRUCCIONES:")
    print("   1. Imprime un tablero de ajedrez (9x6 esquinas interiores)")
    print("   2. Pégalo en una superficie plana y rígida")
    print("   3. Conecta tu teléfono con DroidCam")
    print("   4. Captura 15-20 imágenes desde diferentes ángulos")
    print()
    print("CONTROLES:")
    print("   ESPACIO - Capturar imagen")
    print("   'c'     - Calibrar con imágenes capturadas")
    print("   's'     - Guardar calibración")
    print("   'q'     - Salir")
    print()
    print("CONSEJOS:")
    print("   • Mueve el tablero a diferentes distancias")
    print("   • Inclínalo en diferentes ángulos")
    print("   • Cubre toda el área de la imagen")
    print("   • Asegúrate de que el tablero esté bien iluminado")
    print()
    print("="*70)
    print()
    
    # Inicializar calibrador
    calibrator = CameraCalibrator()
    
    # Abrir cámara (DroidCam)
    print(f"Abriendo DroidCam (índice {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir DroidCam")
        print("Verifica que:")
        print("1. DroidCam esté corriendo en tu teléfono")
        print("2. DroidCam Client esté instalado en tu laptop")
        print("3. Estén conectados a la misma red WiFi")
        return
    
    print("DroidCam conectado")
    print()
    
    # Contador de imágenes capturadas
    images_captured = 0
    images_valid = 0
    
    # Ventanas
    cv2.namedWindow("Calibración - Vista en Vivo", cv2.WINDOW_NORMAL)
    
    calibration_done = False
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("No se pudo leer frame de la cámara")
            break
        
        # Hacer una copia para dibujar
        display_frame = frame.copy()
        
        # Intentar encontrar el tablero
        found, corners = calibrator.find_chessboard_corners(frame)
        
        if found:
            # Dibujar esquinas encontradas
            cv2.drawChessboardCorners(display_frame, CHESSBOARD_SIZE, corners, found)
            
            # Mensaje de éxito
            cv2.putText(display_frame, "Tablero detectado! Presiona ESPACIO", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            # Mensaje de error
            cv2.putText(display_frame, "Tablero NO detectado", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Mostrar contador
        cv2.putText(display_frame, f"Imagenes: {images_valid}/{TARGET_CALIBRATION_IMAGES}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Mostrar frame
        cv2.imshow("Calibración - Vista en Vivo", display_frame)
        
        # Esperar tecla
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        
        elif key == ord(' '):  # ESPACIO - Capturar
            if found:
                # Agregar imagen para calibración
                if calibrator.add_calibration_image(frame):
                    images_captured += 1
                    images_valid += 1
                    
                    # Guardar imagen
                    img_path = CALIBRATION_IMAGES_DIR / f"calib_{images_captured:03d}.jpg"
                    cv2.imwrite(str(img_path), frame)
                    
                    print(f"✅ Imagen {images_valid}/{TARGET_CALIBRATION_IMAGES} capturada: {img_path.name}")
                    
                    if images_valid >= TARGET_CALIBRATION_IMAGES:
                        print(f"\n ¡Listo! Tienes {images_valid} imágenes")
                        print("   Presiona 'c' para calibrar")
                else:
                    print(" Error al procesar la imagen")
            else:
                print("  No se detectó el tablero en la imagen")
        
        elif key == ord('c'):  # Calibrar
            if images_valid >= TARGET_CALIBRATION_IMAGES:
                print("\n Iniciando calibración...")
                
                # Obtener tamaño de imagen
                h, w = frame.shape[:2]
                
                # Calibrar
                if calibrator.calibrate((w, h)):
                    calibrator.print_calibration_info()
                    calibration_done = True
                    print("\n Presiona 's' para guardar la calibración")
                else:
                    print(" La calibración falló")
            else:
                print(f"  Necesitas al menos {TARGET_CALIBRATION_IMAGES} imágenes válidas")
                print(f"   Actualmente tienes: {images_valid}")
        
        elif key == ord('s'):  # Guardar
            if calibration_done:
                if calibrator.save_calibration():
                    print("\n ¡Calibración guardada exitosamente!")
                    print("   Puedes cerrar el programa (presiona 'q')")
                else:
                    print(" Error al guardar la calibración")
            else:
                print("  Primero debes calibrar (presiona 'c')")
    
    # Liberar recursos
    cap.release()
    cv2.destroyAllWindows()
    
    # Resumen final
    print("\n" + "="*70)
    print(" RESUMEN")
    print("="*70)
    print(f"   Imágenes capturadas: {images_captured}")
    print(f"   Imágenes válidas: {images_valid}")
    print(f"   Calibración completada: {' Sí' if calibration_done else 'No'}")
    print("="*70)

if __name__ == "__main__":
    main()
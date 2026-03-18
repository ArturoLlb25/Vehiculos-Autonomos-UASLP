"""
Clase principal de deteccion de carriles
Integra todos los modulos
"""
import cv2
import numpy as np
import sys
from pathlib import Path
from analysis.lane_analyzer import LaneAnalyzer
from analysis.lane_data import LaneData

sys.path.append(str(Path(__file__).parent.parent))

from calibration.camera_calibrator import CameraCalibrator
from detection.image_processor import ImageProcessor
from detection.perspective_transformer import PerspectiveTransformer
from detection.sliding_window import SlidingWindowFinder

class LaneDetector:
    """
    Detector principal de carriles
    Pipeline completo de deteccion
    """
    
    def __init__(self):
        # Modulos
        self.calibrator = CameraCalibrator()
        self.processor = ImageProcessor()
        self.transformer = PerspectiveTransformer()
        self.window_finder = SlidingWindowFinder()
        self.analyzer = LaneAnalyzer()
        
        # Estado
        self.initialized = False
        self.frame_count = 0
        
        # Cargar calibracion
        if self.calibrator.load_calibration():
            print("Calibracion cargada")
        else:
            print("ADVERTENCIA: Calibracion no encontrada")
    
    def initialize(self, image_shape: tuple):
        """
        Inicializa transformador de perspectiva
        
        Args:
            image_shape: (height, width) de las imagenes
        """
        if not self.initialized:
            self.transformer.auto_set_transform(image_shape)
            self.initialized = True
    
    def process_frame(self, image: np.ndarray, visualize: bool = False) -> dict:
        """
        Procesa un frame completo
        
        Args:
            image: Imagen BGR original
            visualize: Si generar imagenes de debug
            
        Returns:
            Diccionario con resultados
        """
        self.frame_count += 1
        
        # Inicializar si es necesario
        if not self.initialized:
            self.initialize(image.shape)
        
        result = {
            'detected': False,
            'left_fit': None,
            'right_fit': None,
            'lane_data': None,
            'visualization': None,
            'debug_images': {}
        }
        
        # 1. Corregir distorsion
        undistorted = self.calibrator.undistort_image(image)
        if visualize:
            result['debug_images']['undistorted'] = undistorted
        
        # 2. Preprocesar (detectar negro)
        binary = self.processor.process_image(undistorted, apply_roi=True)
        if visualize:
            result['debug_images']['binary'] = binary
        
        # 3. Transformar a bird's eye view
        warped = self.transformer.warp(binary)
        if visualize:
            result['debug_images']['warped'] = warped
        
        # 4. Buscar carriles
        use_previous = self.window_finder.detected and self.frame_count > 1
        lane_result = self.window_finder.search_lanes(warped, use_previous=use_previous)
        
        if lane_result['detected']:
            result['detected'] = True
            result['left_fit'] = lane_result['left_fit']
            result['right_fit'] = lane_result['right_fit']
            
            #Analizar geometria
            lane_data=self.analyzer.analyze(
                lane_result['left_fit'],
                lane_result['right_fit'],
                warped.shape
            )
            result['lane_data'] = lane_data

            if visualize:
                result['debug_images']['lane_search'] = lane_result['debug_img']
                
                # Crear visualizacion final
                vis = self.create_visualization(
                    image, warped, lane_result,lane_data
                )
                result['visualization'] = vis
        
        return result
    
    def create_visualization(self, original: np.ndarray, warped: np.ndarray,
                       lane_result: dict, lane_data: LaneData) -> np.ndarray:
        """
        Crea imagen de visualizacion con carriles y metricas
        
        Args:
            original: Imagen original
            warped: Imagen warped
            lane_result: Resultado de busqueda de carriles
            lane_data: Datos geometricos analizados
            
        Returns:
            Imagen con carriles y metricas superpuestos
        """
        # Crear imagen para dibujar carriles
        warp_zero = np.zeros_like(warped).astype(np.uint8)
        color_warp = np.dstack((warp_zero, warp_zero, warp_zero))
        
        # Obtener puntos del carril
        ploty = lane_result['ploty']
        left_fitx = lane_result['left_fitx']
        right_fitx = lane_result['right_fitx']
        
        # Reformat puntos para fillPoly
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right))
        
        # Dibujar area del carril
        cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0))
        
        # Dibujar lineas de carril
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))]).astype(np.int32)
        pts_right = np.array([np.transpose(np.vstack([right_fitx, ploty]))]).astype(np.int32)
        cv2.polylines(color_warp, pts_left, False, (255, 0, 0), thickness=10)
        cv2.polylines(color_warp, pts_right, False, (0, 0, 255), thickness=10)
        
        # Dibujar lookahead point
        if lane_data.lookahead_point_px:
            cv2.circle(color_warp, lane_data.lookahead_point_px, 15, (255, 255, 0), -1)
            cv2.circle(color_warp, lane_data.lookahead_point_px, 20, (255, 255, 0), 3)
        
        # Warp de vuelta a perspectiva original
        newwarp = self.transformer.unwarp(color_warp)
        
        # Combinar con imagen original
        result = cv2.addWeighted(original, 1, newwarp, 0.3, 0)
        
        # Dibujar centro del robot
        h, w = result.shape[:2]
        robot_center = (w // 2, h - 30)
        cv2.circle(result, robot_center, 10, (0, 255, 255), -1)
        cv2.putText(result, "ROBOT", (robot_center[0] - 30, robot_center[1] + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Agregar metricas en la imagen
        self._draw_metrics(result, lane_data)
        
        return result
    
    def _draw_metrics(self, image: np.ndarray, lane_data: LaneData):
        """
        Dibuja metricas en la imagen
        
        Args:
            image: Imagen donde dibujar
            lane_data: Datos geometricos
        """
        h, w = image.shape[:2]
        
        # Panel semi-transparente para metricas
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (350, 240), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
        
        # Preparar textos
        metrics = [
            f"Lateral Error: {lane_data.lateral_error_cm:+.2f} cm",
            f"Normalized: {lane_data.lateral_error_normalized:+.3f}",
            f"Heading: {lane_data.heading_angle_deg:+.2f} deg",
            f"Curvature: {lane_data.average_curvature:.6f}",
            f"Radius: {lane_data.radius_of_curvature_cm:.1f} cm",
            f"Lane Width: {lane_data.lane_width_cm:.2f} cm",
            f"Dist L/R: {lane_data.distance_to_left_cm:.1f}/{lane_data.distance_to_right_cm:.1f}",
            f"Confidence: {lane_data.confidence:.2f}"
        ]
        
        # Dibujar textos
        y_offset = 30
        for i, text in enumerate(metrics):
            # Color segun el tipo de metrica
            if i == 0:  # Error lateral
                if abs(lane_data.lateral_error_cm) < 2:
                    color = (0, 255, 0)  # Verde - bien centrado
                elif abs(lane_data.lateral_error_cm) < 5:
                    color = (0, 255, 255)  # Amarillo - warning
                else:
                    color = (0, 0, 255)  # Rojo - muy desviado
            elif i == 2:  # Heading
                if abs(lane_data.heading_angle_deg) < 5:
                    color = (0, 255, 0)
                elif abs(lane_data.heading_angle_deg) < 15:
                    color = (0, 255, 255)
                else:
                    color = (0, 0, 255)
            else:
                color = (255, 255, 255)  # Blanco para el resto
            
            cv2.putText(image, text, (20, y_offset + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        
        # Indicador visual de error lateral (barra)
        bar_x = 370
        bar_y = 30
        bar_width = 30
        bar_height = 180
        
        # Dibujar barra de fondo
        cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                    (50, 50, 50), -1)
        cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                    (255, 255, 255), 2)
        
        # Linea central
        center_y = bar_y + bar_height // 2
        cv2.line(image, (bar_x, center_y), (bar_x + bar_width, center_y),
                (255, 255, 255), 2)
        
        # Posicion del indicador
        # Normalizar error a rango de la barra
        error_normalized = np.clip(lane_data.lateral_error_normalized, -1, 1)
        indicator_y = int(center_y - error_normalized * (bar_height // 2))
        
        # Color segun magnitud
        if abs(error_normalized) < 0.3:
            indicator_color = (0, 255, 0)
        elif abs(error_normalized) < 0.6:
            indicator_color = (0, 255, 255)
        else:
            indicator_color = (0, 0, 255)
        
        # Dibujar indicador
        cv2.circle(image, (bar_x + bar_width // 2, indicator_y), 12, indicator_color, -1)
        cv2.circle(image, (bar_x + bar_width // 2, indicator_y), 12, (255, 255, 255), 2)
        
        # Labels
        cv2.putText(image, "L", (bar_x + 5, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(image, "R", (bar_x + 5, bar_y + bar_height + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
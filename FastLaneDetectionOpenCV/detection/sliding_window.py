"""
Algoritmo de sliding windows para encontrar carriles
"""

import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from config.detection_config import N_WINDOWS, WINDOW_WIDTH, MIN_PIXELS

class SlidingWindowFinder:
    """
    Encuentra pixeles de carriles usando sliding windows
    """
    
    def __init__(self, n_windows=N_WINDOWS, window_width=WINDOW_WIDTH, min_pixels=MIN_PIXELS):
        self.n_windows = n_windows
        self.window_width = window_width
        self.min_pixels = min_pixels
        
        # Para tracking entre frames
        self.left_fit = None
        self.right_fit = None
        self.detected = False
    
    def find_lane_pixels_histogram(self, binary_warped: np.ndarray) -> tuple:
        """
        Encuentra pixeles de carriles usando histograma y sliding windows
        
        Args:
            binary_warped: Imagen binaria en bird's eye view
            
        Returns:
            (leftx, lefty, rightx, righty, out_img): Coordenadas de pixeles y imagen de debug
        """
        # Crear imagen de salida para visualizacion
        out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
        
        # Histograma de la mitad inferior (tomar mas area)
        histogram = np.sum(binary_warped[binary_warped.shape[0]//3:, :], axis=0)
        
        # Suavizar histograma para reducir ruido
        from scipy.ndimage import gaussian_filter1d
        histogram_smooth = gaussian_filter1d(histogram, sigma=10)
        
        # Encontrar picos del histograma
        midpoint = len(histogram_smooth) // 2
        
        # Buscar pico izquierdo en el cuarto izquierdo de la imagen
        left_quarter = int(midpoint * 0.6)
        leftx_base = np.argmax(histogram_smooth[:left_quarter])
        #leftx_base = np.argmax(histogram_smooth[:midpoint])
        
        # Buscar pico derecho en el cuarto derecho
        right_quarter = int(midpoint * 1.4)
        rightx_base = np.argmax(histogram_smooth[right_quarter:]) + right_quarter
        #rightx_base = np.argmax(histogram_smooth[midpoint:]) + midpoint

        # Si los picos estan muy juntos, rechazar
        # if abs(rightx_base - leftx_base) < binary_warped.shape[1] * 0.2:
        #     # Carriles muy juntos, buscar segundo pico
        #     histogram_temp = histogram_smooth.copy()
        #     histogram_temp[leftx_base-50:leftx_base+50] = 0  # Eliminar primer pico
        #     rightx_base = np.argmax(histogram_temp[midpoint:]) + midpoint
        
        # Altura de cada ventana
        window_height = binary_warped.shape[0] // self.n_windows
        
        # Identificar pixeles no-cero
        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        
        # Posiciones actuales de las ventanas
        leftx_current = leftx_base
        rightx_current = rightx_base
        
        # Listas para almacenar indices de pixeles
        left_lane_inds = []
        right_lane_inds = []
        
        # Iterar por cada ventana
        for window in range(self.n_windows):
            # Identificar limites de ventana en x e y
            win_y_low = binary_warped.shape[0] - (window + 1) * window_height
            win_y_high = binary_warped.shape[0] - window * window_height
            
            # Limites de ventana izquierda
            win_xleft_low = leftx_current - self.window_width
            win_xleft_high = leftx_current + self.window_width
            
            # Limites de ventana derecha
            win_xright_low = rightx_current - self.window_width
            win_xright_high = rightx_current + self.window_width
            
            # Dibujar ventanas en imagen de visualizacion
            cv2.rectangle(out_img, (win_xleft_low, win_y_low),
                        (win_xleft_high, win_y_high), (0, 255, 0), 2)
            cv2.rectangle(out_img, (win_xright_low, win_y_low),
                        (win_xright_high, win_y_high), (0, 255, 0), 2)
            
            # Identificar pixeles no-cero dentro de la ventana
            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                            (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                            (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
            
            # Agregar indices a las listas
            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)
            
            # Si encontramos suficientes pixeles, recentrar ventana
            if len(good_left_inds) > self.min_pixels:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > self.min_pixels:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))
        
        # Concatenar arrays de indices
        try:
            left_lane_inds = np.concatenate(left_lane_inds)
            right_lane_inds = np.concatenate(right_lane_inds)
        except ValueError:
            # No se encontraron pixeles
            left_lane_inds = np.array([])
            right_lane_inds = np.array([])
        
        # Extraer posiciones de pixeles
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]
        
        # Colorear pixeles encontrados para debug
        out_img[lefty, leftx] = [255, 0, 0]  # Azul
        out_img[righty, rightx] = [0, 0, 255]  # Rojo
        
        return leftx, lefty, rightx, righty, out_img
    
    def find_lane_pixels_around_poly(self, binary_warped: np.ndarray, 
                                     left_fit: np.ndarray, right_fit: np.ndarray,
                                     margin: int = 50) -> tuple:
        """
        Busca pixeles de carril alrededor de un polinomio previo
        (Mas rapido que sliding windows, para frames subsecuentes)
        
        Args:
            binary_warped: Imagen binaria en bird's eye view
            left_fit: Coeficientes del polinomio izquierdo [a, b, c]
            right_fit: Coeficientes del polinomio derecho [a, b, c]
            margin: Margen de busqueda alrededor del polinomio
            
        Returns:
            (leftx, lefty, rightx, righty, out_img)
        """
        # Identificar pixeles no-cero
        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        
        # Buscar dentro de la ventana alrededor del polinomio
        left_lane_inds = ((nonzerox > (left_fit[0]*(nonzeroy**2) + left_fit[1]*nonzeroy + 
                          left_fit[2] - margin)) & (nonzerox < (left_fit[0]*(nonzeroy**2) + 
                          left_fit[1]*nonzeroy + left_fit[2] + margin)))
        
        right_lane_inds = ((nonzerox > (right_fit[0]*(nonzeroy**2) + right_fit[1]*nonzeroy + 
                           right_fit[2] - margin)) & (nonzerox < (right_fit[0]*(nonzeroy**2) + 
                           right_fit[1]*nonzeroy + right_fit[2] + margin)))
        
        # Extraer posiciones de pixeles
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]
        
        # Crear imagen de visualizacion
        out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
        
        # Colorear pixeles encontrados
        out_img[lefty, leftx] = [255, 0, 0]
        out_img[righty, rightx] = [0, 0, 255]
        
        return leftx, lefty, rightx, righty, out_img
    
    def fit_polynomial(self, leftx: np.ndarray, lefty: np.ndarray,
                      rightx: np.ndarray, righty: np.ndarray) -> tuple:
        """
        Ajusta polinomios de 2do grado a los pixeles de carril
        
        Args:
            leftx, lefty: Coordenadas de pixeles del carril izquierdo
            rightx, righty: Coordenadas de pixeles del carril derecho
            
        Returns:
            (left_fit, right_fit, valid): Coeficientes y validez
        """
        # Verificar que tengamos suficientes puntos
        if len(leftx) < 10 or len(rightx) < 10:
            return None, None, False
        
        try:
            # Ajustar polinomio de 2do orden
            left_fit = np.polyfit(lefty, leftx, 2)
            right_fit = np.polyfit(righty, rightx, 2)
            
            # Guardar para siguiente frame
            self.left_fit = left_fit
            self.right_fit = right_fit
            self.detected = True
            
            return left_fit, right_fit, True
            
        except np.linalg.LinAlgError:
            # Error en el fitting
            return None, None, False
    
    def generate_lane_points(self, image_shape: tuple, left_fit: np.ndarray, 
                            right_fit: np.ndarray) -> tuple:
        """
        Genera puntos a lo largo de los polinomios para visualizacion
        
        Args:
            image_shape: (height, width) de la imagen
            left_fit: Coeficientes del polinomio izquierdo
            right_fit: Coeficientes del polinomio derecho
            
        Returns:
            (ploty, left_fitx, right_fitx): Arrays de coordenadas
        """
        height = image_shape[0]
        
        # Generar valores de y de arriba a abajo
        ploty = np.linspace(0, height - 1, height)
        
        # Calcular x para cada y usando el polinomio
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
        
        return ploty, left_fitx, right_fitx
    
    def search_lanes(self, binary_warped: np.ndarray, 
                    use_previous: bool = False) -> dict:
        """
        Busca carriles en imagen binaria warped
        
        Args:
            binary_warped: Imagen binaria en bird's eye view
            use_previous: Si usar polinomios previos para busqueda rapida
            
        Returns:
            Diccionario con resultados de deteccion
        """
        result = {
            'detected': False,
            'left_fit': None,
            'right_fit': None,
            'left_fitx': None,
            'right_fitx': None,
            'ploty': None,
            'leftx': None,
            'lefty': None,
            'rightx': None,
            'righty': None,
            'debug_img': None
        }
        
        # SIEMPRE usar sliding windows por ahora (mas robusto)
        # Desactivar busqueda rapida temporalmente
        leftx, lefty, rightx, righty, out_img = self.find_lane_pixels_histogram(binary_warped)
        
        # Verificar que tengamos suficientes pixeles
        if len(leftx) < 10 or len(rightx) < 10:
            # No hay suficientes pixeles
            self.detected = False
            return result
        
        # Ajustar polinomios
        left_fit, right_fit, valid = self.fit_polynomial(leftx, lefty, rightx, righty)
        
        if valid:
            # Validar que los carriles tengan sentido
            # Verificar que no se crucen
            img_height = binary_warped.shape[0]
            img_width = binary_warped.shape[1]
            
            # Evaluar posicion en el fondo de la imagen
            y_eval = img_height - 1
            left_x_bottom = left_fit[0] * y_eval**2 + left_fit[1] * y_eval + left_fit[2]
            right_x_bottom = right_fit[0] * y_eval**2 + right_fit[1] * y_eval + right_fit[2]
            
            # El carril izquierdo debe estar a la izquierda del derecho
            if left_x_bottom >= right_x_bottom:
                # Carriles cruzados - rechazar
                print("ADVERTENCIA: Carriles cruzados detectados")
                self.detected = False
                return result
            
            # Verificar ancho razonable del carril (en pixeles)
            lane_width = right_x_bottom - left_x_bottom
            if lane_width < img_width * 0.1 or lane_width > img_width * 0.8:
                # Ancho de carril no razonable
                print(f"ADVERTENCIA: Ancho de carril no razonable: {lane_width:.1f} px")
                self.detected = False
                return result
            
            # Generar puntos para visualizacion
            ploty, left_fitx, right_fitx = self.generate_lane_points(
                binary_warped.shape, left_fit, right_fit
            )
            
            result['detected'] = True
            result['left_fit'] = left_fit
            result['right_fit'] = right_fit
            result['left_fitx'] = left_fitx
            result['right_fitx'] = right_fitx
            result['ploty'] = ploty
            result['leftx'] = leftx
            result['lefty'] = lefty
            result['rightx'] = rightx
            result['righty'] = righty
            result['debug_img'] = out_img
        
        return result
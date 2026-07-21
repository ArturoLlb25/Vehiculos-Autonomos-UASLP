# Comparacion: UFLD v2 (fine-tuneado) vs OpenCV clasico — mismo video

Ultima actualizacion: 2026-07-21. Prueba solicitada para ver, en paralelo, que tan
bien le iria al pipeline clasico de `FastLaneDetectionOpenCV/` (ya existente en el
repo, sin usar) sobre el mismo `pista_uaslp_01.mp4` usado en el modulo 1.

## 1. Que habia en `FastLaneDetectionOpenCV/`

Un pipeline clasico completo, estilo "Advanced Lane Finding": calibracion de camara
(chessboard, `calibration/`), preprocesamiento (`detection/image_processor.py`),
perspectiva de pajaro (`detection/perspective_transformer.py`), sliding window +
ajuste polinomial (`detection/sliding_window.py`), y analisis geometrico
(`analysis/lane_analyzer.py`, ya calcula `lateral_error_cm`, `heading_angle_deg`,
curvatura, ancho de carril, punto de lookahead — practicamente lo mismo que
`extract_lane_error.py` del modulo 1, pero via umbralizacion de color en vez de una
red neuronal).

**No se modifico nada de ese codigo.** Se escribio `scripts/test_on_pista_video.py`
(nuevo) que corre el pipeline sobre un video de archivo (el original
`test_detection.py` solo soporta camara en vivo) y aplica 4 ajustes SOLO en ese
script, via monkeypatching, sin tocar los archivos originales:

1. **Desactiva la correccion de distorsion**: la calibracion guardada
   (`camera_matrix.pkl`) se hizo a 640x480 (config para DroidCam/webcam), nuestro
   video es 848x478 — aplicarla habria corrompido la geometria en vez de
   corregirla.
2. **Cambia el umbral de deteccion de "brillo" a "color"** (ver seccion 2).
3. **Ensancha el ROI** por defecto (ver seccion 3).
4. **Recalibra pixeles->cm** con el ancho real medido de la pista (13.5cm) en vez
   de la heuristica generica `TAPE_WIDTH_CM * 8`.

## 2. Hallazgo 1: el umbral de "negro" no sirve para esta pista — es cinta AZUL

`config/detection_config.py` asume **cinta negra sobre piso claro**
(`BLACK_THRESHOLD_MAX`, comentarios "Ancho de la cinta negra") — ese era el
supuesto original del proyecto, de antes de construir la pista real. La pista que
se construyo al final es **cartoncillo blanco con cinta AZUL MARINO**. Con el
umbral de brillo original, la deteccion fue de **0.3% de los frames** (4/1400):
el umbral confundia el piso de madera (oscuro) con la cinta, y tras el ROI +
limpieza morfologica casi no sobrevivia nada real.

Se muestrearon pixeles reales de la cinta (`scripts/_debug_threshold.py`) y se
confirmo que en HSV caen en **H≈95-135 (azul), S>80** (bien saturados) — muy
distinto del piso de madera o el cartoncillo (baja saturacion). Cambiando el
umbral de "V bajo" a un rango de color azul (`cv2.inRange` en HSV), la mascara
binaria queda limpia y completa (ver `_debug_out/dbg_hsv_blue_mask_clean.png`),
subiendo la deteccion a **3.4%** solo con este cambio.

## 3. Hallazgo 2: el ROI/perspectiva genericos no calzan con esta grabacion

Con el umbral de color ya arreglado, la deteccion seguia baja (3.4%). Causa: el
ROI por defecto (trapecio generico, mitad inferior, 10%-90% de ancho) fue pensado
para una vista tipo dashcam; en nuestra grabacion (celular muy cerca de la pista,
angulo picado, igual que se documento para `heading_deg` en el modulo 1 y 2) **una
de las dos lineas seguido cae fuera del ROI**, incluso si es visible en el frame
original. Ensanchando el ROI a casi todo el frame, la deteccion subio a **16.7%**
(234/1400 frames) — pero **muchos frames simplemente no muestran las dos lineas a
la vez sin importar el ROI** (la linea que "sale" de cuadro por la perspectiva
extrema, no por el recorte).

## 4. Resultado final y comparacion directa

| Metodo | Cobertura util | Notas |
|---|---|---|
| UFLD v2 preentrenado (baseline) | ~5.3% (falsos positivos) | detecta, pero sobre vetas de madera, no la cinta |
| UFLD v2 fine-tuneado (modulo 1) | 15.5% con ambas lineas reales | mismo techo que OpenCV clasico, ver abajo |
| **UFLD v2 fine-tuneado + fallback 1 linea** (modulo 1/2) | **88.6%** | unico que tiene fallback de 1 sola linea |
| **OpenCV clasico (color azul + ROI ancho)** | **16.7%** (234/1400) | requiere ambas lineas SIEMPRE, sin fallback |

El ~15-17% no es coincidencia entre ambos metodos: es aproximadamente la fraccion
real de frames de `pista_uaslp_01.mp4` donde **ambas** lineas caben en cuadro a la
vez, dado lo cerca/oblicuo que se grabo. Es un techo impuesto por la grabacion, no
por el algoritmo — **ambos metodos coinciden en esto**, lo cual es una buena senal
de que el diagnostico (camara demasiado cerca/oblicua) es correcto y no un
artefacto de un solo enfoque.

Cuando el OpenCV clasico SI detecta, la calidad es buena: en un frame de ejemplo
dio `lane_width_cm=13.52` (el real medido es 13.5cm, calibracion correcta) y
`confidence=1.00`; en otro frame de curva cerrada el ajuste polinomial se
distorsiona un poco (`lane_width_cm=9.73`, `confidence=0.72`) — esperable, ya que
un polinomio de 2do grado + perspectiva generica no compensa bien curvas muy
cerradas vistas desde este angulo. Estadisticas sobre los 234 frames detectados:
`heading_angle_deg` mediana de |valor| = 7.4° (vs 46.5° de UFLD v2 con fallback
incluido) — coherente: cuando el OpenCV clasico detecta ambas lineas, tiende a ser
en los tramos menos extremos de la grabacion.

## 5. Conclusion / recomendacion

- El OpenCV clasico **si es viable** para esta pista (alto contraste cinta
  azul/cartoncillo, ideal para umbral de color) una vez corregido el supuesto
  equivocado de "cinta negra". No es una mala idea de respaldo.
- Su debilidad estructural frente al modulo 1 es la **falta de fallback de una
  sola linea** — UFLD v2 fine-tuneado ya tiene eso (seccion 8.5 de
  `docs/module1-lane-detection.md`) y por eso llega a 88.6% de cobertura util
  contra el 16.7% del clasico en el mismo video. Se le podria agregar un fallback
  similar (usando el ancho de carril calibrado) si se quiere seguir esta ruta.
- **No vale la pena calibrar ROI/perspectiva del clasico con precision usando
  este video** — mismo argumento que con `Kp_angle` en el modulo 2: la grabacion
  no representa la geometria final de la camara montada en el chasis. Repetir
  esta comparacion con video de la camara ya montada antes de decidir cual
  metodo usar en el robot final (o si conviene combinar ambos: OpenCV clasico
  como fallback rapido/sin-GPU si UFLD v2 no detecta nada).

## 6. Segunda prueba: video con camara mas nivelada (`pista_angulo_nuevo.mp4`) — otro cuarto

Se grabo un segundo video sosteniendo el celular ~15cm de altura y menos picado
(mas cerca de la geometria final montada en el chasis), pero **en otro cuarto**
(recamara, piso/muebles distintos a `pista_uaslp_01.mp4`). Se corrieron los mismos
dos pipelines. Resultado, **antes** de filtrar por calidad:

| Metodo | Frames "detectados" (crudo) |
|---|---|
| UFLD v2 fine-tuneado + fallback | 48.7% |
| OpenCV clasico (color azul + ROI ancho) | 19.3% |

A primera vista parecia que UFLD v2 mejoraba mucho. **Al revisar los frames
visualmente, no es asi**: el modelo fine-tuneado esta detectando con confianza
**bordes de muebles** (un buro de madera, un ropero, una bolsa de plastico en el
piso) como si fueran el carril — en varios frames la pista real SI aparece en el
video (chiquita, en una esquina) pero el modelo la ignora y "detecta" la comoda de
al lado. Es el mismo modo de falla que el modelo preentrenado original (seccion
6.1 de `docs/module1-lane-detection.md`), y tiene sentido: **el fine-tuning se
hizo con 91 frames de UN SOLO cuarto** (piso de madera especifico, muebles
especificos, luz especifica) — el modelo aprendio a reconocer ESE cuarto, no
"cinta azul en general". Al cambiar de cuarto, no generaliza.

**El OpenCV clasico si tiene una ventaja real aqui**: al ser deteccion por color
(azul en HSV), no deberia importarle el cuarto — y visualmente, varios frames
detectados SI siguen la cinta real correctamente (ver
`_debug_out/na_ocv_51.png`, `na_ocv_120.png`). Pero al filtrar por su propio
umbral de confianza (`MIN_CONFIDENCE=0.6`, ya definido en
`config/detection_config.py` y basado en que tan cercano esta el ancho de carril
detectado al real):

| Metodo | Video viejo (mismo cuarto) | Video nuevo (otro cuarto) |
|---|---|---|
| OpenCV clasico, confianza>=0.6 | **15.9%** de los frames | **0.8%** de los frames |

Es decir: el ROI/perspectiva (calibrados con numeros fijos, no con las lineas
reales del segundo video) tampoco transfirieron bien al cambiar de encuadre/altura
de camara. **Conclusion corregida: ninguno de los dos metodos "generaliza
gratis" a un cuarto/encuadre nuevo sin recalibrar** — UFLD v2 necesita frames
anotados de ese cuarto para fine-tunear, y el clasico necesita su ROI/perspectiva
(y posiblemente el rango de color) recalibrados para esa camara/encuadre
especifico. Cambiar de cuarto/setup de grabacion reinicia el trabajo de
calibracion de ambos enfoques, cada vez.

**Recomendacion practica:** antes de seguir iterando, conviene fijar **un solo
lugar/encuadre de grabacion definitivo** (idealmente el mismo lugar y
altura/angulo de camara que tendra el EV3 en su recorrido final) y hacer ahi todo
el trabajo de calibracion/anotacion una sola vez, en vez de repetirlo cada vez que
cambia el cuarto o la forma de sostener la camara.

## 7. Archivos agregados

- `FastLaneDetectionOpenCV/scripts/test_on_pista_video.py`: corre el pipeline
  existente sobre un video de archivo (en vez de camara en vivo), con los 4
  ajustes de la seccion 1.
- `FastLaneDetectionOpenCV/scripts/_debug_threshold.py`: script de diagnostico
  usado para encontrar el rango HSV correcto de la cinta azul y visualizar
  ROI/perspectiva/mascara en cada etapa.

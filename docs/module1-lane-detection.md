# Modulo 1 — Pipeline de deteccion de carril (UFLD v2)

Estado: **funcionando end-to-end sobre `example.mp4` del repo original**. Pendiente:
probar con video real de la pista UASLP y calibrar las constantes fisicas.

Ultima actualizacion: 2026-07-20.

## 1. Hardware / SO de referencia

| Item | Valor |
|---|---|
| Laptop | HP Victus 15 |
| GPU | NVIDIA GeForce RTX 2050 (4 GB VRAM, arquitectura Ampere, sm_86) |
| CPU | AMD Ryzen 5 7535HS |
| RAM | 8 GB |
| SO | Windows 11 |
| Driver NVIDIA | 592.27 (`nvidia-smi` reporta CUDA 13.1 como version maxima soportada por el driver) |
| Gestor de entornos | Anaconda3 (`C:\Users\artur\anaconda3`), no estaba en el PATH de PowerShell — se corrio `conda init powershell` |

**Nota sobre CUDA 13.1 vs 12.1:** lo que reporta `nvidia-smi` es la version maxima de
CUDA que soporta el *driver*, no una version de CUDA instalada. Los drivers NVIDIA son
retrocompatibles, por lo que wheels de PyTorch compilados contra CUDA 12.1 corren sin
problema sobre un driver que soporta hasta 13.1. Se eligio el build `cu121` de PyTorch
por ser el mas probado con arquitecturas Ampere/Turing y con este tipo de repos de
vision (UFLD v2, de 2022).

## 2. Entorno conda

Nombre del entorno: **`vehiculo-autonomo`**, Python 3.10 (UFLD v2 pide Python 3.7 en su
INSTALL.md original, pero esa version es EOL y no tiene wheels de PyTorch cu12x; 3.10
es compatible tanto con UFLD v2 como con Ultralytics/YOLOv8 del modulo 2).

```powershell
# una sola vez
conda init powershell   # ya ejecutado; requiere reabrir la terminal para que "conda" quede en el PATH

conda create -n vehiculo-autonomo python=3.10 -y
conda activate vehiculo-autonomo

# PyTorch con CUDA 12.1 (wheels oficiales, no via conda channel)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# dependencias de UFLD v2 (requirements.txt del repo) + utilidades propias
pip install opencv-python tqdm tensorboard addict scikit-learn pathspec imagesize ujson gdown ultralytics
```

Verificacion de que PyTorch ve la GPU:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2.5.1+cu121 True NVIDIA GeForce RTX 2050
```

Versiones exactas instaladas (`pip freeze`): ver [`LaneDetection_UFLDv2/environment-freeze.txt`](../LaneDetection_UFLDv2/environment-freeze.txt).
Paquetes clave:

| Paquete | Version |
|---|---|
| torch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| torchaudio | 2.5.1+cu121 |
| opencv-python | 5.0.0.93 |
| ultralytics (YOLOv8, para modulo 2) | 8.4.102 |
| scikit-learn | 1.7.2 |
| addict / pathspec / imagesize / ujson | requeridos por UFLD v2 (`requirements.txt` del repo) |
| gdown | 6.1.0 (descarga de pesos desde Google Drive) |

Para recrear el entorno en otra maquina:
```powershell
conda create -n vehiculo-autonomo python=3.10 -y
conda activate vehiculo-autonomo
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r LaneDetection_UFLDv2/environment-freeze.txt
```

## 3. Estructura del repo (nuevo)

```
Vehiculo-Autonomo/
├── CONTROL/                         (ya existia)
├── FastLaneDetectionOpenCV/         (ya existia)
├── docs/
│   └── module1-lane-detection.md    (este archivo)
└── LaneDetection_UFLDv2/
    ├── Ultra-Fast-Lane-Detection-v2/   <- git submodule, https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2
    ├── scripts/
    │   └── extract_lane_error.py      <- script propio (ver seccion 5)
    ├── weights/                       <- pesos .pth descargados (gitignored, ver seccion 4)
    ├── test_videos/                   <- videos de la pista (gitignored)
    ├── outputs/                       <- videos anotados + CSVs generados (gitignored)
    └── environment-freeze.txt         <- pip freeze del entorno usado
```

UFLD v2 se agrego como **git submodule** (no como fork/copy) para poder actualizarlo
facilmente y no mezclar su historial con el del proyecto:
```
git submodule add https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git LaneDetection_UFLDv2/Ultra-Fast-Lane-Detection-v2
```
Al clonar el repo del proyecto en otra maquina, hace falta:
```
git submodule update --init --recursive
```

## 4. Pesos preentrenados

UFLD v2 provee modelos entrenados en 3 datasets (CULane, Tusimple, CurveLanes), cada
uno con backbone ResNet18 o ResNet34. Para arrancar el pipeline se descargo:

| Dataset | Backbone | F1 (paper) | Config | Peso descargado |
|---|---|---|---|---|
| **CULane** | **ResNet18** | 75.0 | `configs/culane_res18.py` | `LaneDetection_UFLDv2/weights/culane_res18.pth` (825 MB) |

Fuente: Google Drive, id `1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W`
(enlace en el README del repo: https://drive.google.com/file/d/1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W/view).
Descargado con `gdown`:
```powershell
python -m gdown "https://drive.google.com/uc?id=1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W" -O LaneDetection_UFLDv2/weights/culane_res18.pth
```

Otros pesos disponibles si se quiere comparar (mismo procedimiento, cambiando el id):

| Dataset | Backbone | F1 | Google Drive id |
|---|---|---|---|
| CULane | ResNet34 | 76.0 | `1AjnvAD3qmqt_dGPveZJsLZ1bOyWv62Yj` |
| Tusimple | ResNet18 | 96.11 | `1Clnj9-dLz81S3wXiYtlkc4HVusCb978t` |
| Tusimple | ResNet34 | 96.24 | `1pkz8homK433z39uStGK3ZWkDXrnBAMmX` |

**Importante — dominio de entrenamiento:** estos pesos se entrenaron con video de
carretera real (autopistas chinas, camara al frente de un auto). Nuestra pista es una
maqueta a escala LEGO con base negra/gris oscuro y lineas blancas + linea central
amarilla discontinua, vista probablemente desde una camara de celular a baja altura.
Es un dominio visual muy distinto (iluminacion, escala, texturas, perspectiva), asi
que **es esperable que la precision baje** al correr sobre video de la pista real. El
plan es:
1. Validar el pipeline completo con estos pesos (hecho, seccion 6).
2. Probar sobre clips cortos de la pista real para ver que tan bien generaliza.
3. Si la deteccion es pobre, recolectar un dataset propio (frames de la pista +
   anotaciones) y hacer fine-tuning de `culane_res18.pth`, o evaluar una alternativa
   mas simple (deteccion por color/umbral en `FastLaneDetectionOpenCV/`, que ya existe
   en el repo) como fallback/comparacion.

## 5. Script propio: `extract_lane_error.py`

`demo.py` (el script de visualizacion que trae el repo original) **no sirve
directamente para un video arbitrario**: espera la estructura de dataset de CULane/
Tusimple (listas `test*.txt` apuntando a imagenes ya extraidas). Para poder correr
sobre nuestro propio video (o un stream MJPEG/RTSP del celular por WiFi) se escribio
`LaneDetection_UFLDv2/scripts/extract_lane_error.py`, que:

1. Carga el config (`configs/culane_res18.py`) y el checkpoint igual que `demo.py`.
2. Corre inferencia frame a frame sobre cualquier fuente que abra `cv2.VideoCapture`
   (archivo de video, indice de camara, o URL http/rtsp — util para la app "IP
   Webcam" en Android que expone la camara del celular como `http://IP:PUERTO/video`).
3. Decodifica la salida del modelo (`pred2coords_by_lane`, adaptado de la funcion
   `pred2coords` de `demo.py` pero devolviendo siempre un dict de 4 carriles con
   indices fijos `{0,1,2,3}` en vez de una lista de longitud variable) y calcula:
   - **`lateral_error_px`** / **`lateral_error_m`**: distancia horizontal entre el
     punto medio del carril (usando el carril ego-izquierdo=indice 1 y
     ego-derecho=indice 2, convencion de CULane) mas cercano al vehiculo, y el centro
     de la imagen (ajustado por `--camera-center-offset-px` si la camara no queda
     centrada en el chasis).
   - **`heading_deg`**: angulo de la linea central del carril (ajuste lineal
     `x = m*y + b` sobre los puntos medios izquierda/derecha) respecto al eje vertical
     de la camara.
4. Escribe un CSV por frame y opcionalmente un video anotado + ventana de preview.

### Convencion de signos (validar en la pista real antes de usar en el PID)

- `lateral_error_px/m > 0` → el centro del carril detectado esta a la **derecha** del
  centro de la imagen → el vehiculo esta desviado hacia la **izquierda**.
- `heading_deg > 0` → el carril, de lejos hacia cerca, se inclina hacia la
  **derecha**.

**Bug encontrado y corregido (2026-07-21):** `_fit_heading()` calculaba
`atan(m)` directo (m=dx/dy de los puntos, ordenados de lejos a cerca), pero eso
da el signo CONTRARIO a esta convencion — con `m>0`, el carril en realidad se
curva hacia la **izquierda** (visto desde el vehiculo hacia adelante), no hacia
la derecha. Como el error lateral si tenia el signo correcto, y
`PIDController` combina ambos terminos asumiendo la misma convencion, el
heading invertido hacia que el demo (modulo 2) diera vuelta al lado contrario
la mayoria del tiempo una vez que `Kp_angle` empezo a dominar sobre
`Kp_lateral`. Se corrigio negando el resultado (`return -math.degrees(...)`).
Esto NO cambia ninguna de las estadisticas de `docs/module2-pid-controller.md`
(saturacion, jitter, etc. son todas funciones de `abs(heading_deg)` o simetricas
ante un cambio de signo global) — solo corrige la direccion real de la
instruccion.

### Uso

```powershell
conda activate vehiculo-autonomo
python LaneDetection_UFLDv2\scripts\extract_lane_error.py `
  --config LaneDetection_UFLDv2\Ultra-Fast-Lane-Detection-v2\configs\culane_res18.py `
  --weights LaneDetection_UFLDv2\weights\culane_res18.pth `
  --video LaneDetection_UFLDv2\test_videos\pista_uaslp_01.mp4 `
  --output LaneDetection_UFLDv2\outputs\pista_uaslp_01_annotated.mp4 `
  --csv LaneDetection_UFLDv2\outputs\pista_uaslp_01_signal.csv `
  --lane-width-m 0.40 `
  --show
```

Para el celular transmitiendo por WiFi (ej. app IP Webcam):
```powershell
... --video http://192.168.1.50:8080/video
```

Parametros relevantes:
- `--lane-width-m`: ancho real del carril/pista en metros. Se usa junto con el ancho
  en pixeles detectado en cada frame para estimar un factor px→m **por frame** (no es
  una homografia real, solo una aproximacion valida cerca de la fila de referencia
  usada). Para algo mas preciso a futuro conviene calibrar una homografia (vista de
  pajaro) con la camara ya fija en el chasis.
- `--camera-center-offset-px`: si la camara del celular no queda perfectamente
  centrada en el chasis, este offset corrige el eje de referencia del error lateral.
- `--smooth-alpha`: suavizado exponencial (EMA) de `lateral_error` y `heading` antes
  de loguearlos, para no alimentar al PID con ruido frame a frame. `1.0` = sin
  suavizar (default), valores tipicos `0.2–0.5`.

### Columnas del CSV de salida

`frame_idx, t_s, lateral_error_px, lateral_error_m, heading_deg, lane_width_px, left_detected, right_detected, lateral_error_px_smooth, heading_deg_smooth`

## 6. Prueba de humo (smoke test) realizada

Se corrio el pipeline completo sobre `example.mp4` (video de demo incluido en el repo
UFLD v2, carretera real, 1280x720 @ 25fps), 60 frames, con `culane_res18.pth`:

```powershell
python LaneDetection_UFLDv2\scripts\extract_lane_error.py `
  --config LaneDetection_UFLDv2\Ultra-Fast-Lane-Detection-v2\configs\culane_res18.py `
  --weights LaneDetection_UFLDv2\weights\culane_res18.pth `
  --video LaneDetection_UFLDv2\Ultra-Fast-Lane-Detection-v2\example.mp4 `
  --output LaneDetection_UFLDv2\outputs\example_annotated.mp4 `
  --csv LaneDetection_UFLDv2\outputs\example_signal.csv `
  --lane-width-m 3.5 `
  --max-frames 60
```

Resultado: **corrio sin errores**, deteccion consistente de ambos carriles ego
(`left_detected=True`, `right_detected=True` en los 60 frames), `lateral_error_px`
alrededor de 100–115 px y `heading_deg` alrededor de 22–25° (esperable, es un tramo
con curva en el video de demo). Esto confirma que el modelo carga, la GPU se usa, y la
extraccion de error lateral / heading funciona correctamente.

### 6.1 Prueba sobre la pista real: `culane_res18.pth` preentrenado NO generaliza

Con `pista_uaslp_01.mp4` (video real de la pista, 848x478 @ 29.9fps, 1400 frames,
grabado con celular): pista de cartoncillo blanquecino con lineas de cinta azul
marino (carril de ~12-15 cm de ancho, lineas de ~1.1 cm), camara muy cerca y en
angulo picado.

| Metrica | Valor |
|---|---|
| Frames con ambos carriles "detectados" | 5.3% (74/1400) |
| Frames sin ninguna deteccion | 84.8% (1187/1400) |

Al inspeccionar visualmente los frames "detectados" (`outputs/frames/anno_both_236.png`),
los puntos caen sobre las **vetas de madera del piso de fondo**, no sobre la cinta —
son falsos positivos, no aciertos reales. Confirma la sospecha de la seccion 4: el
contraste de esta pista (fondo claro, lineas oscuras) es el **inverso** de CULane
(asfalto oscuro, lineas claras), ademas de una escala y perspectiva completamente
distintas. **Conclusion: hace falta fine-tuning con dataset propio antes de que este
pipeline sirva en la pista real** — ver seccion 7.

## 7. Problema encontrado en Windows y solucion: NVIDIA DALI / `my_interp`

`utils/common.py` (usado por `model/model_*.py` para `initialize_weights`, entre
otras cosas) hace a nivel de modulo:
```python
from data.dali_data import TrainCollect
```
y `data/dali_data.py` importa `nvidia.dali` (NVIDIA DALI, acelerador de carga de
datos para **entrenamiento**) y `my_interp` (extension CUDA propia del repo, que se
compila con `sh build.sh`, requiere `nvcc` + build tools — solo se usa para funciones
auxiliares de entrenamiento/perdidas, no en `demo.py`).

**Ninguna de las dos tiene wheels para Windows** (DALI es Linux-only) y compilar
`my_interp` requeriria instalar el CUDA Toolkit completo + Visual Studio Build Tools,
lo cual no hace falta para hacer inferencia. Como no se necesita entrenar en esta
etapa, `extract_lane_error.py` reemplaza `data.dali_data` por un modulo vacio en
`sys.modules` **antes** de importar cualquier cosa del repo UFLD v2 (ver el bloque
`_dali_stub` al inicio del script), evitando tocar el codigo del submodulo. Si mas
adelante se necesita **entrenar/fine-tunear** en esta laptop, hay que resolver esto
de verdad (probablemente mas facil entrenar en Linux/WSL2 o Colab que pelear con DALI
en Windows nativo).

## 8. Fine-tuning con dataset propio

Dado que `culane_res18.pth` no generaliza a la pista (seccion 6.1), se decidio
fine-tunear en vez de cambiar a CV clasica, para mantener el enfoque de deep
learning del stack original.

### 8.1 Bloqueo encontrado: el entrenamiento oficial tambien depende de DALI

Ademas del problema de la seccion 7 (import a nivel de modulo), el **loader de
entrenamiento real** (`utils.common.get_train_loader` → `data.dali_data.TrainCollect`)
usa NVIDIA DALI para decodificar imagenes, aplicar aumentado (rotacion/escala/
traslacion) de forma consistente a la imagen Y a los puntos anotados, y despues usa
el kernel CUDA propio `my_interp` para interpolar esos puntos (ya aumentados) sobre
la rejilla `row_anchor`/`col_anchor`. Ninguno de los dos corre en Windows nativo.

Como `culane_res18.py` tiene `use_aux=False` (no hace falta mascara de segmentacion,
solo puntos de carril), se reimplemento ese loader en PyTorch puro:

- `scripts/ufldv2_compat.py`: setup de imports + `build_cfg`/`build_model`/
  `load_weights` compartidos entre inferencia y entrenamiento (para garantizar que
  `row_anchor`/`col_anchor` sea *exactamente* igual en ambos).
- `scripts/dataset_finetune.py`: `LaneFinetuneDataset`, un `torch.utils.data.Dataset`
  que lee las anotaciones (puntos click de `annotate_lanes.py`), aplica aumentado
  aleatorio (rotacion ±5°, escala 0.9-1.1x, traslacion ±3%) con `cv2.warpAffine` +
  transformacion de puntos por la misma matriz afin, e interpola los puntos
  (aumentados) sobre `row_anchor`/`col_anchor` con `np.interp` (equivalente a lo que
  hacia `my_interp`, sin CUDA). Produce exactamente `labels_row`, `labels_col`,
  `labels_row_float`, `labels_col_float` con la misma forma/semantica que
  `TrainCollect`, asi que **el resto del repo (arquitectura del modelo, perdidas en
  `utils/loss.py`, `utils.common.inference`/`calc_loss`, optimizador/scheduler en
  `utils/factory.py`) se reutiliza sin ningun cambio** — todo eso ya era PyTorch puro.
- `scripts/train_finetune.py`: loop de entrenamiento propio (un solo GPU, sin
  distribuido, sin `eval_lane` del repo que requiere el binario C++ de evaluacion de
  CULane) que parte de `culane_res18.pth` como inicializacion, entrena con el dataset
  propio, guarda el mejor checkpoint segun perdida de validacion, y loguea a
  TensorBoard.

Solo se anotan 2 lineas por frame (izquierda/derecha), mapeadas a los indices de
carril 1 y 2 de la convencion CULane (ego-izquierda/ego-derecha); los indices 0 y 3
(carriles extremos) quedan siempre "ausentes", correcto porque nuestra pista no
tiene esas lineas.

Se valido el pipeline completo (dataset + entrenamiento + guardado de checkpoint)
con anotaciones sinteticas/inventadas antes de pedir el trabajo manual de anotacion
real — corrio sin errores, perdida bajando consistentemente epoch a epoch.

### 8.2 Herramienta de anotacion: `scripts/annotate_lanes.py`

Se extrajeron 100 frames distribuidos uniformemente de `pista_uaslp_01.mp4` a
`LaneDetection_UFLDv2/dataset/images/` (con `scripts/extract_frames.py`).

```powershell
conda activate vehiculo-autonomo
python LaneDetection_UFLDv2\scripts\annotate_lanes.py `
  --images LaneDetection_UFLDv2\dataset\images `
  --annotations LaneDetection_UFLDv2\dataset\annotations.json
```

Controles: clic izquierdo agrega un punto a la linea activa; `1`/`2` cambia entre
linea izquierda/derecha; `z` deshace; `c` limpia la linea activa; `espacio`/`enter`
guarda el frame y avanza; `s` marca el frame como sin carril visible (skip); `b`
retrocede; `q` guarda y sale (retomable despues, arranca donde se quedo). El progreso
se guarda en `dataset/annotations.json` despues de cada frame — ese archivo **si se
versiona en git** (es texto, y es el trabajo manual valioso); la carpeta
`dataset/images/` no se versiona (se regenera con `extract_frames.py`).

### 8.3 Entrenar

Una vez anotados los ~100 frames:

```powershell
conda activate vehiculo-autonomo
python LaneDetection_UFLDv2\scripts\train_finetune.py `
  --config LaneDetection_UFLDv2\Ultra-Fast-Lane-Detection-v2\configs\culane_res18.py `
  --init-weights LaneDetection_UFLDv2\weights\culane_res18.pth `
  --images-dir LaneDetection_UFLDv2\dataset\images `
  --annotations LaneDetection_UFLDv2\dataset\annotations.json `
  --out LaneDetection_UFLDv2\weights\culane_res18_uaslp_finetuned.pth `
  --epochs 80 --batch-size 4 --lr 0.002
```

El checkpoint resultante (`{'model': state_dict}`) es compatible directamente con
`extract_lane_error.py` (mismo `--weights`). Con ~85-100 frames de train es muy
probable que haga falta iterar hiperparametros (lr, epochs, augmentacion) y evaluar
sobre el video completo con `extract_lane_error.py` para ver si mejora la tasa de
deteccion real (no solo la perdida de validacion, que puede ser engañosa con un
dataset tan chico).

### 8.4 Resultado del primer fine-tuning (2026-07-21)

Dataset: 91 frames anotados utilizables (40 con ambas lineas, 47 solo izquierda, 4
solo derecha) -> 78 train / 13 val. 80 epochs, `Adam lr=0.002`, batch=4, partiendo de
`culane_res18.pth`. Checkpoint: `weights/culane_res18_uaslp_finetuned.pth`
(mejor val_loss=4.64 en epoch 50; val_loss bajo de 9.2 a ~4.6-4.8, val_ext_row/col
~97%).

Validado corriendo `extract_lane_error.py` sobre `pista_uaslp_01.mp4` completo
(1400 frames) y comparando contra el baseline preentrenado (seccion 6.1):

| Metrica | Baseline (`culane_res18.pth`) | Fine-tuneado |
|---|---|---|
| Ambas lineas detectadas | 5.3% (falsos positivos sobre el piso) | 15.5% (reales, sobre la cinta) |
| Al menos una linea detectada | ~15% | **88.6%** |
| Sin ninguna deteccion | 84.8% | 11.4% |

Inspeccion visual (`outputs/frames/ft_*.png`) confirma que ahora los puntos caen
**sobre la cinta azul real**, incluyendo en el tramo de curva cerrada donde antes el
baseline daba falsos positivos sobre las vetas de madera del fondo. Mejora clara y
medible con solo ~100 frames anotados a mano.

### 8.5 Fallback de una sola linea (implementado)

`compute_lane_signal()` antes solo calculaba `lateral_error_px/m` cuando **ambas**
lineas se detectaban en el mismo frame (15.5% de los frames), desperdiciando el
88.6% de frames donde se detecta *al menos una*. Se agrego `WidthCalibrator`
(`extract_lane_error.py`): un ajuste lineal online `ancho_carril_px(y) = m*y + b`,
acumulado globalmente durante todo el video a partir de los frames donde **ambas**
lineas se ven a la vez (emparejando puntos que comparten exactamente el mismo `y`,
es decir el mismo indice de `row_anchor`). Con eso calibrado (minimo 20 muestras),
cuando solo se detecta una linea se estima la posicion de la otra usando el ancho
calibrado a esa altura de imagen, y el heading se aproxima con la pendiente de la
unica linea visible (asumiendo que es aprox. paralela al eje del carril).

Nueva columna en el CSV: `signal_source` (`both` / `left_only` / `right_only` /
`none`) — indica si `lateral_error_px/m` viene de deteccion directa o de
estimacion por fallback, para que el controlador pueda ponderar la confianza si
hace falta.

Resultado sobre `pista_uaslp_01.mp4` completo: cobertura de `lateral_error_px` subio
de 15.5% a **88.6%** de los frames (exactamente el mismo % que "al menos una linea
detectada", como se esperaba). Distribucion: `both`=217, `left_only`=770,
`right_only`=254, `none`=159. Verificado visualmente (`outputs/frames/fb_*.png`) que
las estimaciones de fallback dan valores de error en el mismo rango de magnitud que
las detecciones directas (decenas de pixeles), consistente.

**Caveat documentado en el codigo:** el fallback asume que el ancho de carril en
pixeles a esa altura de imagen es representativo del punto usado; en curvas muy
cerradas la perspectiva puede introducir error adicional no corregido. Validar con
la camara ya montada en el chasis antes de confiar en el fallback para control fino.

## 9. Siguientes pasos (modulo 1)

- [x] Grabar un clip de la pista UASLP con el celular y correr `extract_lane_error.py`
      — confirmado que `culane_res18.pth` preentrenado no generaliza (seccion 6.1).
- [x] Medir el ancho real de la pista/carril (~12-15 cm) y las lineas (~1.1 cm).
- [x] Anotar los 100 frames de `dataset/images/` con `annotate_lanes.py` (91 utilizables).
- [x] Correr `train_finetune.py` con las anotaciones reales (80 epochs).
- [x] Validar el checkpoint fine-tuneado sobre `pista_uaslp_01.mp4` completo:
      detecciones subieron de 5.3% a 15.5% (ambas lineas) / 88.6% (al menos una),
      confirmado visualmente que los puntos caen sobre la cinta real (seccion 8.4).
- [x] Fallback de una sola linea en `compute_lane_signal()` (seccion 8.5) —
      cobertura de `lateral_error_px` subio de 15.5% a 88.6% de los frames.
- [ ] Si hace falta mas precision: anotar mas frames (posiblemente de clips
      adicionales en distintas condiciones) y re-entrenar, o afinar hiperparametros
      (lr, epochs, augmentacion) del fine-tuning actual.
- [ ] Validar el fallback especificamente en curvas cerradas (caveat de perspectiva,
      seccion 8.5) antes de usarlo para control fino.
- [ ] Montar la camara en el chasis, medir su offset horizontal respecto al eje
      central y fijar `--camera-center-offset-px`.
- [ ] Conectar `lateral_error_m` / `heading_deg` (columnas `*_smooth` del CSV) como
      entrada del controlador PID / Pure Pursuit (modulo 2, carpeta `CONTROL/`).
- [ ] Repetir este mismo proceso de documentacion para YOLOv8 (deteccion de
      obstaculos) y el fine-tuning de señales (modulo 3).

# Modulo 2 — Controlador PID

Estado: controlador refactorizado, retuneado con un barrido de ganancias contra la
senal real del modulo 1, saturacion 0% con las nuevas ganancias recomendadas (ver
seccion 5). Pendiente: retunear otra vez cuando exista video con la camara ya
montada en el chasis, y conectar en lazo cerrado real (Bluetooth, al final del
proyecto).

Ultima actualizacion: 2026-07-21.

## 1. Codigo previo encontrado en `CONTROL/`

Ya existian 3 prototipos (no tocados, se dejaron intactos como notas/prueba de
concepto del propio usuario):

- `pid.py`: `LaneData`, `Robot` (modelo cinematico diferencial, L=15cm, R=2.8cm),
  `PIDController` (P doble sobre error lateral+angular, I y D sobre el lateral) +
  simulacion animada sobre un **circuito sintetico inventado** (no viene de vision
  real).
- `pp.py`: variante solo-P (mal nombrada "PPController", no es Pure Pursuit real,
  es el mismo PID sin I/D).
- `puirse.py`: Pure Pursuit real (formula `Omega = 2*V*sin(alpha)/Ld` con punto de
  mira / lookahead), tambien sobre el circuito sintetico.

Los tres duplican las mismas clases `LaneData`/`Robot` casi identicas.

## 2. Lo que se agrego

- **`CONTROL/pid_controller.py`**: version limpia e importable de `LaneData`,
  `Robot` y `PIDController` (mismas formulas/ganancias que `pid.py`, solo
  reorganizado — sin animacion ni ejecucion al importar), para reusar tanto en
  simulacion sintetica como en datos reales.
- **`CONTROL/replay_from_vision.py`**: alimenta el `PIDController` con la senal
  REAL generada por el modulo 1 (`LaneDetection_UFLDv2/scripts/extract_lane_error.py`
  → columnas `lateral_error_m`, `heading_deg`, `signal_source` del CSV), en vez del
  carril sintetico. Convierte metros→cm para ser consistente con el modelo `Robot`
  (L=15cm, R=2.8cm). Genera:
  - un CSV con los comandos `V_cmd_cms`/`Omega_cmd_rads` por frame,
  - una figura con 3 paneles (error lateral coloreado por `signal_source`, Omega
    comandado con lineas de saturacion, V comandado) para inspeccionar
    visualmente que tan agresivo/oscilante seria el controlador.

  **Importante:** esto es un replay de **lazo abierto**, no una simulacion cerrada.
  El error del CSV viene de mover la camara del celular a mano sobre la pista, no
  de un robot reaccionando a esos comandos — por eso no se simula una trayectoria
  del robot (seria enganoso). Sirve para juzgar la suavidad/saturacion de la
  respuesta del controlador frente a ruido real de vision, no para predecir la
  trayectoria fisica.

Uso:
```powershell
conda activate vehiculo-autonomo
python CONTROL\replay_from_vision.py --csv LaneDetection_UFLDv2\outputs\pista_uaslp_01_finetuned_fallback_signal.csv
```

## 3. Hallazgo critico: `Kp_angle=45` satura casi siempre con la camara actual

Con las ganancias originales de `pid.py` (`Kp_lateral=0.8, Kp_angle=45.0, Ki=0.005,
Kd=0.1`, `MAX_TURN_RATE_RAD=1.5`) corridas sobre `pista_uaslp_01.mp4`:

| Metrica | Valor |
|---|---|
| Omega saturado (\|Omega\|>=1.5 rad/s) | **86.9%** de los frames |
| Error lateral | razonable: -4 a +5 cm (pista de 13.5cm) |
| `heading_deg` (mediana de \|valor\|) | **46.5°** (percentil 95 = 74.4°, max=78.6°) |

El controlador se comporta practicamente todo-o-nada (siempre al maximo giro). La
causa: `Kp_angle=45` fue tuneado para el circuito sintetico de `pid.py`, donde los
angulos de heading eran pequenos (curvas suaves de un circuito de decenas de cm).
En la pista real, `heading_deg` (calculado en `extract_lane_error.py` como la
pendiente de la linea de carril en espacio-imagen) llega a decenas de grados —
con `Kp_angle=45`, un heading de solo 2° ya aporta ~1.57 rad/s al comando, mas que
suficiente para saturar por si solo.

**Por que `heading_deg` es tan grande ahora mismo:** `pista_uaslp_01.mp4` se grabo
con el celular en la mano, muy cerca de la pista y en angulo picado (ver
`docs/module1-lane-detection.md`), muy distinto a como vera la pista una camara
montada al frente del chasis del EV3 (mas nivelada, mas lejos del piso). Es
esperable que, una vez montada la camara en el chasis, `heading_deg` tome valores
mucho mas moderados para las mismas curvas reales. **Conclusion: no tiene sentido
afinar `Kp_angle` con precision usando esta grabacion — hay que esperar a tener
video con la camara ya montada en el chasis.**

### Mitigacion mientras tanto

Bajando `Kp_angle` a un valor bajo (`--kp-angle 0.3`), la saturacion baja a 25.3% y
el comando `Omega` responde proporcionalmente al error en vez de estar pegado a
los limites (ver `LaneDetection_UFLDv2/outputs/pista_uaslp_01_pid_replay_tuned.png`
vs. `..._pid_replay.png` con las ganancias originales). El ~25% de saturacion
restante viene principalmente del termino `Kp_lateral` durante los tramos con
mayor desviacion (~4-5cm, ~30-37% del ancho de carril) — ahi saturar puede ser
razonable (corregir fuerte cuando el error es grande), pero **ni `Kp_lateral=0.8`
ni `MAX_TURN_RATE_RAD=1.5` se han validado contra la velocidad angular real que
puede dar el EV3** (son valores heredados del prototipo sintetico).

## 4b. Nota sobre el segundo video (`pista_angulo_nuevo.mp4`, otro cuarto)

Se probo un segundo video grabado en otro cuarto (camara mas nivelada, ~15cm de
altura). Confirmo dos cosas por separado: (1) al girar sosteniendo el celular a
mano, la camara pierde la pista por completo en varios tramos (esperable, no es
representativo de una camara fija en el chasis) y (2) el modelo de vision
fine-tuneado en el modulo 1 **no generaliza a un cuarto distinto** (detecta
muebles con confianza en vez de la cinta real, ver
`docs/module1c-classic-cv-comparison.md` seccion 6). Como ese video no da senal de
vision confiable, el retuneo de esta seccion se quedo con `pista_uaslp_01.mp4`
(el cuarto ya calibrado) en vez de cambiar de fuente de datos otra vez.

## 5. Barrido de ganancias (`tune_pid_gains.py`)

Se escribio `CONTROL/tune_pid_gains.py`: prueba una grilla de
`Kp_lateral × Kp_angle × Ki × Kd` (576 combinaciones) sobre el mismo CSV real del
modulo 1, calculando para cada combinacion: `%` de frames con `Omega` saturado,
"jitter" (desviacion estandar del cambio de `Omega` frame a frame) y `|Omega|`
promedio (que tan reactivo es el controlador).

**Cuidado con el primer intento de scoring:** minimizar saturacion+jitter a secas
cae en una trampa — el "optimo" trivial es apagar el controlador (ganancias casi
cero), que nunca satura ni oscila pero tampoco corrige nada (la primera corrida dio
`Kp_lateral=0.05, Kp_angle=0, Kd=0` con `|Omega|` promedio de solo 0.058 rad/s,
inutil en la practica). Se corrigio el criterio: primero filtrar combinaciones con
saturacion baja (<=5%), y DENTRO de esas buscar la **mas reactiva** (mayor `|Omega|`
promedio), no la mas apagada.

**Ganancias recomendadas:** `Kp_lateral=0.05, Kp_angle=1.0, Ki=0.002, Kd=0.0`
(`V_max=25, MAX_TURN_RATE_RAD=1.5` sin cambios). Resultado sobre
`pista_uaslp_01.mp4` completo:

| Metrica | Ganancias originales (`pid.py`) | Ganancias recomendadas |
|---|---|---|
| Kp_lateral / Kp_angle / Ki / Kd | 0.8 / 45.0 / 0.005 / 0.1 | 0.05 / 1.0 / 0.002 / 0.0 |
| Omega saturado | 86.9% | **0.0%** |
| Omega media / desv.std | +0.780 / 1.166 | +0.438 / 0.615 |
| Omega max abs | 1.500 (pegado) | 1.472 (nunca llega al limite) |

Nota que `Kp_angle` termino siendo el termino dominante (1.0) y `Kp_lateral` casi
irrelevante (0.05) — coherente con los datos: el error lateral real es chico
(tipicamente bajo 1cm, rara vez pasa de 4-5cm en un carril de 13.5cm), mientras que
`heading_deg` sigue siendo la senal que mas varia con la curva de la pista. Grafica
en `LaneDetection_UFLDv2/outputs/pista_uaslp_01_pid_replay_recommended.png`: el
comando `Omega` ahora sube y baja siguiendo la curva real (ver el tramo ~8-16s
donde el carril se desvia y el error lateral llega a +4-5cm), en vez de estar pegado
al limite todo el tiempo.

Uso:
```powershell
python CONTROL\tune_pid_gains.py --csv LaneDetection_UFLDv2\outputs\pista_uaslp_01_finetuned_fallback_signal.csv
```

**Advertencia que sigue aplicando:** estas ganancias se tunearon contra
`pista_uaslp_01.mp4` (camara muy cerca/oblicua). Es un buen punto de partida
razonable (0% saturacion, respuesta proporcional), pero hay que revalidarlas
cuando exista video con la geometria de camara final montada en el chasis —
mismo argumento que en la seccion 3.

## 5b. Bug de signo en `heading_deg` (encontrado durante el demo, corregido)

Al armar `demo_driving_instructions.py` se detecto que la instruccion de manejo
(GIRA IZQUIERDA/DERECHA) salia invertida la mayoria de las veces. Causa: signo
incorrecto en `_fit_heading()` de `extract_lane_error.py` (modulo 1) — ver el
detalle completo y la correccion en `docs/module1-lane-detection.md`, seccion
"Convencion de signos". Las estadisticas de esta seccion (saturacion, jitter,
ganancias recomendadas) siguen siendo validas sin cambios (son funciones de
`abs(heading_deg)` o simetricas ante un cambio de signo global) — solo estaba
mal la direccion real de la instruccion, ya corregida.

## 6. Siguientes pasos (modulo 2)

- [x] Retunear ganancias con `tune_pid_gains.py` sobre la senal real — nuevas
      ganancias recomendadas en la seccion 5, 0% de saturacion.
- [ ] Montar la camara en el chasis del EV3 (fija, mas nivelada) y grabar clips
      nuevos de la pista **en el mismo cuarto ya calibrado** (ver seccion 4b —
      cambiar de cuarto rompe la vision, no solo la geometria).
- [ ] Re-correr `extract_lane_error.py` + `tune_pid_gains.py` sobre esos clips
      cuando la vision este confirmada funcionando ahi, y comparar contra las
      ganancias de la seccion 5.
- [ ] Medir la velocidad angular maxima real del EV3 (rad/s) para fijar
      `MAX_TURN_RATE_RAD` con un valor real, no heredado del prototipo sintetico.
- [ ] Revisar si conviene suavizar `Omega`/`V` comandados con las columnas
      `*_smooth` de `extract_lane_error.py` (`--smooth-alpha`) en vez de las
      crudas en `replay_from_vision.py`/`tune_pid_gains.py`.
- [ ] Implementar Pure Pursuit (`puirse.py` ya tiene una base real) alimentado
      con datos reales, igual que se hizo aqui para PID, y comparar los dos
      enfoques (`Kp` vs Pure Pursuit) sobre la misma senal real.
- [ ] Maquina de estados (NAVEGAR/FRENAR/ESQUIVAR) — modulo 3, depende de YOLOv8
      para obstaculos/senales.
- [ ] Conectar el controlador al EV3 real por Bluetooth (al final del proyecto,
      segun el plan original) — reemplazar el replay de CSV por la salida en vivo
      de `extract_lane_error.py` alimentando `PIDController` en tiempo real.

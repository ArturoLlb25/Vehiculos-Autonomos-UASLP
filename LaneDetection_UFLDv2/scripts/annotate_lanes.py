"""
annotate_lanes.py
==================
Herramienta interactiva para anotar manualmente las 2 lineas de carril
(izquierda/derecha) en los frames candidatos, como base para el fine-tuning
de UFLD v2 sobre la pista UASLP.

Controles:
  clic izquierdo   agrega un punto a la linea ACTIVA (ver barra de estado)
  1                cambia la linea activa a IZQUIERDA (verde)
  2                cambia la linea activa a DERECHA (amarillo)
  z                deshace el ultimo punto de la linea activa
  c                borra todos los puntos de la linea activa
  espacio / enter  guarda este frame y avanza al siguiente
  s                marca el frame como "sin carril visible" (skip) y avanza
  b                retrocede al frame anterior (para corregir)
  q                guarda progreso y sale (se puede retomar despues)

Recomendacion: clickear cada linea de POCOS a MUCHOS puntos (3-6 basta si la
linea es recta o casi recta; mas puntos si hay curva), en cualquier orden -- el
script los ordena por coordenada Y antes de guardar.

Progreso: se guarda en dataset/annotations.json despues de cada frame, asi que
se puede cerrar y retomar en cualquier momento (vuelve a abrir donde se quedo).

Uso:
    python annotate_lanes.py --images ../dataset/images --annotations ../dataset/annotations.json
"""
import argparse
import json
import os

import cv2

LEFT_COLOR = (0, 200, 0)
RIGHT_COLOR = (0, 220, 220)
ACTIVE_THICK = 2


def load_annotations(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_annotations(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def sorted_by_y(points):
    return sorted(points, key=lambda p: p[1])


class Annotator:
    def __init__(self, images_dir, ann_path):
        self.images_dir = images_dir
        self.ann_path = ann_path
        self.files = sorted(f for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        if not self.files:
            raise RuntimeError(f"no se encontraron imagenes en {images_dir}")
        self.data = load_annotations(ann_path)

        self.idx = 0
        # arrancar en el primer frame sin anotar todavia, si existe
        for i, fn in enumerate(self.files):
            if fn not in self.data:
                self.idx = i
                break

        self.active = "left"
        self.cur_left = []
        self.cur_right = []
        self._load_frame_state()

        cv2.namedWindow("anotar carril")
        cv2.setMouseCallback("anotar carril", self._on_mouse)

    def _load_frame_state(self):
        fn = self.files[self.idx]
        entry = self.data.get(fn)
        if entry and not entry.get("skipped"):
            self.cur_left = [list(p) for p in entry["lanes"].get("left", [])]
            self.cur_right = [list(p) for p in entry["lanes"].get("right", [])]
        else:
            self.cur_left = []
            self.cur_right = []

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            (self.cur_left if self.active == "left" else self.cur_right).append([x, y])

    def _draw(self):
        fn = self.files[self.idx]
        img = cv2.imread(os.path.join(self.images_dir, fn))
        vis = img.copy()

        for pts, color, label in [(self.cur_left, LEFT_COLOR, "L"), (self.cur_right, RIGHT_COLOR, "R")]:
            spts = sorted_by_y(pts)
            for i, (x, y) in enumerate(spts):
                cv2.circle(vis, (x, y), 4, color, -1)
                cv2.putText(vis, f"{label}{i}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            for (x1, y1), (x2, y2) in zip(spts, spts[1:]):
                cv2.line(vis, (x1, y1), (x2, y2), color, 1)

        annotated_count = sum(1 for f in self.files if f in self.data)
        status = [
            f"frame {self.idx+1}/{len(self.files)}  ({fn})   anotados: {annotated_count}/{len(self.files)}",
            f"linea activa: {'IZQUIERDA' if self.active == 'left' else 'DERECHA'}  "
            f"(1=izq 2=der  z=deshacer c=limpiar  espacio=guardar+siguiente  s=skip  b=atras  q=salir)",
        ]
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (vis.shape[1], 42), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.5, vis, 0.5, 0)
        cv2.putText(vis, status[0], (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(vis, status[1], (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.imshow("anotar carril", vis)

    def _commit_frame(self, skipped=False):
        fn = self.files[self.idx]
        if skipped:
            self.data[fn] = {"skipped": True, "lanes": {"left": [], "right": []}}
        else:
            self.data[fn] = {
                "skipped": False,
                "lanes": {
                    "left": sorted_by_y(self.cur_left),
                    "right": sorted_by_y(self.cur_right),
                },
            }
        save_annotations(self.ann_path, self.data)

    def run(self):
        while True:
            self._draw()
            key = cv2.waitKey(20) & 0xFF

            if key == ord("q"):
                self._commit_frame()
                break
            elif key == ord("1"):
                self.active = "left"
            elif key == ord("2"):
                self.active = "right"
            elif key == ord("z"):
                lst = self.cur_left if self.active == "left" else self.cur_right
                if lst:
                    lst.pop()
            elif key == ord("c"):
                if self.active == "left":
                    self.cur_left = []
                else:
                    self.cur_right = []
            elif key in (32, 13):  # espacio o enter
                self._commit_frame()
                if self.idx < len(self.files) - 1:
                    self.idx += 1
                    self._load_frame_state()
                else:
                    print("ya es el ultimo frame. presiona q para salir.")
            elif key == ord("s"):
                self._commit_frame(skipped=True)
                if self.idx < len(self.files) - 1:
                    self.idx += 1
                    self._load_frame_state()
            elif key == ord("b"):
                if self.idx > 0:
                    self.idx -= 1
                    self._load_frame_state()

        cv2.destroyAllWindows()
        annotated = sum(1 for f in self.files if f in self.data and not self.data[f].get("skipped"))
        skipped = sum(1 for f in self.files if f in self.data and self.data[f].get("skipped"))
        print(f"progreso guardado en {self.ann_path}")
        print(f"anotados: {annotated}  saltados: {skipped}  pendientes: {len(self.files) - annotated - skipped}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--annotations", required=True)
    args = p.parse_args()
    Annotator(args.images, args.annotations).run()


if __name__ == "__main__":
    main()

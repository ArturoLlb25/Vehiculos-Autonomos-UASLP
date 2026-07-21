import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))
from detection.image_processor import ImageProcessor
from detection.perspective_transformer import PerspectiveTransformer

video = sys.argv[1]
frame_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 400

cap = cv2.VideoCapture(video)
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ok, frame = cap.read()
cap.release()
if not ok:
    print("no se pudo leer el frame")
    sys.exit(1)

hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
v = hsv[:, :, 2]
print("V channel stats: min", v.min(), "max", v.max(), "mean", v.mean())

proc = ImageProcessor()
binary = proc.detect_black_lanes(frame)
print("pixeles 'negro' detectados (threshold actual):", int((binary > 0).sum()), "/", binary.size)

roi_vertices = proc.get_default_roi(frame.shape)
clean = proc.process_image(frame, apply_roi=True)
print("pixeles tras ROI+morfologia:", int((clean > 0).sum()))

out_dir = Path(__file__).parent / "_debug_out"
out_dir.mkdir(exist_ok=True)

cv2.imwrite(str(out_dir / "dbg_frame.png"), frame)
cv2.imwrite(str(out_dir / "dbg_v_channel.png"), v)
cv2.imwrite(str(out_dir / "dbg_binary_raw.png"), binary)
cv2.imwrite(str(out_dir / "dbg_binary_roi.png"), clean)

roi_vis = frame.copy()
cv2.polylines(roi_vis, [roi_vertices], True, (0, 0, 255), 3)
cv2.imwrite(str(out_dir / "dbg_roi_overlay.png"), roi_vis)

transformer = PerspectiveTransformer()
transformer.auto_set_transform(frame.shape)
warp_vis = transformer.draw_transform_region(frame)
cv2.imwrite(str(out_dir / "dbg_perspective_src.png"), warp_vis)
warped_binary = transformer.warp(clean)
cv2.imwrite(str(out_dir / "dbg_warped_binary.png"), warped_binary)
print("pixeles en warped:", int((warped_binary > 0).sum()))
print("guardado en", out_dir)

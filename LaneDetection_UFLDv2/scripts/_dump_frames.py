import cv2
import sys

src = sys.argv[1]
out_prefix = sys.argv[2]
indices = [int(x) for x in sys.argv[3:]]

cap = cv2.VideoCapture(src)
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if ok:
        path = f"{out_prefix}_{idx}.png"
        cv2.imwrite(path, frame)
        print("wrote", path)
    else:
        print("failed to read frame", idx)
cap.release()

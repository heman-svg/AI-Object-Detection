import cv2
from ultralytics import YOLO
import numpy as np
import time
import random

# ==============================
# 1. AUTO DETECT WORKING CAMERA
# ==============================
def find_camera():
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"[INFO] Camera found at index {i}")
            return cap
        cap.release()

    print("[ERROR] No camera found")
    return None


cap = find_camera()

if cap is None:
    exit()


# ==============================
# 2. LOAD MODEL (FAST VERSION)
# ==============================
model = YOLO("yolov8s.pt")   # Nano model = fastest
model.fuse()                 # Speed optimization

# Warm-up model
dummy = np.zeros((480, 640, 3), dtype=np.uint8)
model(dummy, verbose=False)

print("[INFO] Model ready")


# ==============================
# 3. SET RESOLUTION
# ==============================
cap.set(3, 640)
cap.set(4, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


# ==============================
# 4. COLOR MAP PER CLASS
# ==============================
color_map = {}

def get_color(cls_id):
    if cls_id not in color_map:
        random.seed(cls_id * 42)
        color_map[cls_id] = tuple(
            random.randint(120, 255) for _ in range(3)
        )
    return color_map[cls_id]


for i in range(80):
    get_color(i)


# ==============================
# 5. DRAW HELPERS
# ==============================
def draw_rounded_box(img, pt1, pt2, color, thickness=2, r=10):
    x1, y1 = pt1
    x2, y2 = pt2

    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)

    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)

    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)


def draw_label(img, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thick = 1

    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    pad = 5

    cv2.rectangle(
        img,
        (x, max(0, y - th - pad * 2)),
        (x + tw + pad * 2, y),
        color,
        -1
    )

    cv2.putText(
        img,
        text,
        (x + pad, y - pad),
        font,
        scale,
        (255, 255, 255),
        thick,
        cv2.LINE_AA
    )


# ==============================
# 6. FPS STATE
# ==============================
fps = 0.0
prev_time = time.time()
frame_count = 0
last_boxes = []


# ==============================
# 7. MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()

    if not ret:
        print("[ERROR] Failed to grab frame")
        break

    frame_resized = cv2.resize(frame, (640, 480))

    # FPS calculation
    frame_count += 1
    curr_time = time.time()

    if curr_time - prev_time >= 0.5:
        fps = frame_count / (curr_time - prev_time)
        frame_count = 0
        prev_time = curr_time

    # YOLO detection
    results = model(frame_resized, stream=True, verbose=False)
    last_boxes = []

    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])

            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            color = get_color(cls)

            last_boxes.append(
                (x1, y1, x2, y2, label, conf, color)
            )

            print("Detected:", label)

    # Transparent overlay
    overlay = frame_resized.copy()
    detection_counts = {}

    for (x1, y1, x2, y2, label, conf, color) in last_boxes:
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        detection_counts[label] = detection_counts.get(label, 0) + 1

    cv2.addWeighted(
        overlay, 0.07,
        frame_resized, 0.93,
        0,
        frame_resized
    )

    # Draw boxes + labels
    for (x1, y1, x2, y2, label, conf, color) in last_boxes:
        draw_rounded_box(
            frame_resized,
            (x1, y1),
            (x2, y2),
            color
        )

        # Confidence bar
        filled_w = int((x2 - x1) * conf)

        cv2.rectangle(
            frame_resized,
            (x1, y2 + 3),
            (x2, y2 + 7),
            (40, 40, 40),
            -1
        )

        cv2.rectangle(
            frame_resized,
            (x1, y2 + 3),
            (x1 + filled_w, y2 + 7),
            color,
            -1
        )

        draw_label(
            frame_resized,
            f"{label} {conf * 100:.0f}%",
            x1,
            y1,
            color
        )

    # ==============================
    # HUD DISPLAY
    # ==============================
    h, w = frame_resized.shape[:2]

    cv2.putText(
        frame_resized,
        f"FPS: {fps:.1f}",
        (w - 150, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    total = sum(detection_counts.values())

    cv2.putText(
        frame_resized,
        f"Objects Detected: {total}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    y_offset = h - 20

    for obj, cnt in list(detection_counts.items())[:5]:
        cv2.putText(
            frame_resized,
            f"{obj}: {cnt}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        y_offset -= 20

    # Show output
    cv2.imshow("AI Object Detection", frame_resized)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==============================
# 8. CLEANUP
# ==============================
cap.release()
cv2.destroyAllWindows()
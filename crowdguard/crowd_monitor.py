import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.ensemble import IsolationForest
from flask import Flask, jsonify
import threading
import time

# ── Configuration ──────────────────────────────────────────────────────────────
CROWD_LIMIT      = 10
YOLO_MODEL       = "yolov8s.pt"
CAMERA_INDEX     = 0
INPUT_SIZE       = 320
FLASK_PORT       = 5000

# ── Optical Flow Settings ──────────────────────────────────────────────────────
LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)
FEATURE_PARAMS = dict(
    maxCorners=100,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7,
)
REFRESH_INTERVAL = 15
MAX_TRAIL_LEN    = 20

# ── Heatmap Settings ───────────────────────────────────────────────────────────
HEATMAP_DECAY = 0.92
HEATMAP_ALPHA = 0.45
HEATMAP_BLUR  = 31
HEATMAP_GAIN  = 6

# ── Shared State ───────────────────────────────────────────────────────────────
state = {
    "person_count": 0,
    "alert_status": "SAFE",
    "anomaly":      False,
    "fps":          0.0,
}

# ── Flask App ──────────────────────────────────────────────────────────────────
app = Flask(__name__)


@app.route("/")
def dashboard():
    return open("dashboard/index.html").read()


@app.route("/status")
def status():
    return jsonify(state)


# ── Helper Functions ───────────────────────────────────────────────────────────
def get_person_mask(frame, boxes):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for (x1, y1, x2, y2) in boxes:
        mask[y1:y2, x1:x2] = 255
    return mask


def update_heatmap(heatmap, boxes, shape):
    heatmap *= HEATMAP_DECAY
    h, w = shape[:2]
    for (x1, y1, x2, y2) in boxes:
        cx = np.clip((x1 + x2) // 2, 0, w - 1)
        cy = np.clip(y2, 0, h - 1)
        heatmap[cy, cx] += HEATMAP_GAIN
    np.clip(heatmap, 0, 255, out=heatmap)
    return heatmap


def render_heatmap(frame, heatmap):
    blurred = cv2.GaussianBlur(heatmap.astype(np.float32),
                               (HEATMAP_BLUR, HEATMAP_BLUR), 0)
    norm    = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    colored = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
    mask    = (norm > 5).astype(np.uint8)[:, :, np.newaxis]
    overlay = np.where(mask,
                       cv2.addWeighted(frame, 1 - HEATMAP_ALPHA,
                                       colored, HEATMAP_ALPHA, 0),
                       frame)
    return overlay.astype(np.uint8)


# ── Isolation Forest Anomaly Detector ─────────────────────────────────────────
class AnomalyDetector:
    def __init__(self, window=50):
        self.model   = IsolationForest(contamination=0.1, random_state=42)
        self.history = []
        self.window  = window
        self.trained = False

    def update(self, count, velocities):
        avg_vel = float(np.mean(velocities)) if len(velocities) > 0 else 0.0
        self.history.append([count, avg_vel])
        if len(self.history) > self.window:
            self.history.pop(0)
        if len(self.history) >= 20:
            self.model.fit(self.history)
            self.trained = True
        if self.trained:
            pred = self.model.predict([[count, avg_vel]])
            return pred[0] == -1
        return False


# ── Main Detection Loop ────────────────────────────────────────────────────────
def camera_detection():
    model    = YOLO(YOLO_MODEL)
    detector = AnomalyDetector()
    cap      = cv2.VideoCapture(CAMERA_INDEX)

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Cannot open camera.")
        return

    h, w        = frame.shape[:2]
    heatmap     = np.zeros((h, w), dtype=np.float32)
    prev_gray   = None
    prev_pts    = None
    trails      = []
    frame_idx   = 0
    show_heatmap = True
    t_prev      = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── YOLO Detection ────────────────────────────────────────────────
        results      = model(frame, imgsz=INPUT_SIZE, verbose=False)
        count        = 0
        person_boxes = []

        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == 0:
                    count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    person_boxes.append((x1, y1, x2, y2))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"Person", (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # ── Heatmap ───────────────────────────────────────────────────────
        heatmap = update_heatmap(heatmap, person_boxes, frame.shape)
        if show_heatmap:
            frame = render_heatmap(frame, heatmap)

        # ── Optical Flow ──────────────────────────────────────────────────
        velocities = []
        if prev_gray is not None and prev_pts is not None and len(prev_pts) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_pts, None, **LK_PARAMS)
            if next_pts is not None:
                good_new = next_pts[status.flatten() == 1]
                good_old = prev_pts[status.flatten() == 1]
                new_trails = []
                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    nx, ny = int(new.ravel()[0]), int(new.ravel()[1])
                    ox, oy = int(old.ravel()[0]), int(old.ravel()[1])
                    vel = np.sqrt((nx - ox)**2 + (ny - oy)**2)
                    velocities.append(vel)
                    trail = trails[i] if i < len(trails) else []
                    trail.append((nx, ny))
                    if len(trail) > MAX_TRAIL_LEN:
                        trail.pop(0)
                    new_trails.append(trail)
                    cv2.arrowedLine(frame, (ox, oy), (nx, ny),
                                    (0, 165, 255), 2, tipLength=0.4)
                for trail in new_trails:
                    for j in range(1, len(trail)):
                        alpha = int(255 * j / len(trail))
                        cv2.line(frame, trail[j-1], trail[j],
                                 (alpha, 0, 255 - alpha), 1)
                trails   = new_trails
                prev_pts = good_new.reshape(-1, 1, 2)

        # ── Refresh Feature Points ────────────────────────────────────────
        needs_refresh = (frame_idx % REFRESH_INTERVAL == 0
                         or prev_pts is None
                         or (prev_pts is not None and len(prev_pts) < 5))
        if needs_refresh:
            if person_boxes:
                mask    = get_person_mask(frame, person_boxes)
                new_pts = cv2.goodFeaturesToTrack(gray, mask=mask, **FEATURE_PARAMS)
                if new_pts is not None:
                    prev_pts = new_pts
                    trails   = [[] for _ in range(len(new_pts))]
            else:
                prev_pts = None
                trails   = []

        # ── Anomaly Detection ─────────────────────────────────────────────
        is_anomaly = detector.update(count, velocities)

        # ── Update Shared State ───────────────────────────────────────────
        t_now = time.time()
        fps   = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        state["person_count"] = count
        state["alert_status"] = "ALERT" if count > CROWD_LIMIT else "SAFE"
        state["anomaly"]      = bool(is_anomaly)
        state["fps"]          = round(fps, 1)

        # ── HUD ───────────────────────────────────────────────────────────
        alert_col = (0, 0, 255) if state["alert_status"] == "ALERT" else (0, 200, 0)
        anom_col  = (0, 0, 255) if is_anomaly else (0, 200, 0)

        cv2.putText(frame, f"People : {count}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Status : {state['alert_status']}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, alert_col, 2)
        cv2.putText(frame, f"Anomaly: {'YES' if is_anomaly else 'NO'}",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, anom_col, 2)
        cv2.putText(frame, f"FPS    : {fps:.1f}",
                    (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        cv2.putText(frame, f"Pts    : {len(prev_pts) if prev_pts is not None else 0}",
                    (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        cv2.putText(frame, "H: heatmap  R: reset  ESC: quit",
                    (20, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        prev_gray  = gray.copy()
        frame_idx += 1

        cv2.imshow("CrowdGuard — Smart AI Crowd Monitoring", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key in (ord('h'), ord('H')):
            show_heatmap = not show_heatmap
        elif key in (ord('r'), ord('R')):
            heatmap[:] = 0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    t = threading.Thread(target=camera_detection, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=FLASK_PORT)

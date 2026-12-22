import argparse
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
VIEW_W, VIEW_H = 960, 540
PANEL_W = 270
TRACKBAR_WIN = "CCTV"
TRACKBAR_NAME = "Confidence x100"
GALLERY_WIN = "Saved Photos"
VIDEO_WIN = "Saved Videos"
GRAPH_W, GRAPH_H = 236, 90
GRAPH_EVERY = 12
ARROW_KEYS = {
    65361: (-1, 0), 65362: (0, -1), 65363: (1, 0), 65364: (0, 1),
    2424832: (-1, 0), 2490368: (0, -1),
    2555904: (1, 0), 2621440: (0, 1),
}
def fit_frame(frame):
    h, w = frame.shape[:2]
    scale = min(VIEW_W / w, VIEW_H / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((VIEW_H, VIEW_W, 3), dtype=np.uint8)
    left = (VIEW_W - size[0]) // 2
    top = (VIEW_H - size[1]) // 2
    canvas[top:top + size[1], left:left + size[0]] = resized
    return canvas, (left, top, size[0], size[1])
def correct_brightness(frame, previous_gamma):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    level = float(np.median(gray))
    if level < 85:
        target = 120
        label = "BRIGHTEN"
    elif level > 170:
        target = 140
        label = "DIM"
    else:
        target = level
        label = "NORMAL"
    if label == "NORMAL":
        desired_gamma = 1.0
    else:
        measured = min(254.0, max(1.0, level))
        desired_gamma = math.log(target / 255.0) / math.log(measured / 255.0)
        desired_gamma = float(np.clip(desired_gamma, 0.5, 2.0))
    gamma = previous_gamma * 0.8 + desired_gamma * 0.2
    lut = np.clip((np.arange(256) / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(frame, lut), gamma, label
def zoom_to_person(frame, box, previous_center, previous_zoom):
    x1, y1, x2, y2 = box
    box_w, box_h = max(1, x2 - x1), max(1, y2 - y1)
    target_zoom = float(np.clip(0.75 * min(VIEW_W / box_w, VIEW_H / box_h), 1.0, 2.0))
    target_center = ((x1 + x2) / 2, (y1 + y2) / 2)
    center = (previous_center[0] * 0.75 + target_center[0] * 0.25,
              previous_center[1] * 0.75 + target_center[1] * 0.25)
    zoom = previous_zoom * 0.75 + target_zoom * 0.25
    crop_w, crop_h = round(VIEW_W / zoom), round(VIEW_H / zoom)
    left = int(np.clip(round(center[0] - crop_w / 2), 0, VIEW_W - crop_w))
    top = int(np.clip(round(center[1] - crop_h / 2), 0, VIEW_H - crop_h))
    cropped = frame[top:top + crop_h, left:left + crop_w]
    result = cv2.resize(cropped, (VIEW_W, VIEW_H), interpolation=cv2.INTER_LINEAR)
    return result, center, zoom, (left, top)
def on_mouse_click(event, x, y, flags, state):
    if event != cv2.EVENT_LBUTTONDOWN or not (0 <= x < VIEW_W and 0 <= y < VIEW_H):
        return
    if state["manual_box"] is not None:
        state["manual_box"] = None
        return
    source_x = state["view_left"] + x / state["view_zoom"]
    source_y = state["view_top"] + y / state["view_zoom"]
    cx = int(np.clip(round(source_x), 90, VIEW_W - 90))
    cy = int(np.clip(round(source_y), 90, VIEW_H - 90))
    state["manual_box"] = (cx - 90, cy - 90, cx + 90, cy + 90)


def move_manual_box(box, direction, step=25):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    dx, dy = direction
    x1 = int(np.clip(x1 + dx * step, 0, VIEW_W - width))
    y1 = int(np.clip(y1 + dy * step, 0, VIEW_H - height))
    return (x1, y1, x1 + width, y1 + height)
def render_activity_plot(history):
    values = list(history)
    active_now = bool(values) and values[-1] == 1
    color = "lime" if active_now else "gray"
    fig = plt.figure(figsize=(GRAPH_W / 100, GRAPH_H / 100), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(values, color=color, linewidth=1.4)
    if values:
        ax.fill_between(range(len(values)), values, color=color, alpha=0.25)
    ax.set_ylim(-0.15, 1.15)
    ax.set_xticks([])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["OFF", "ON"], fontsize=6, color="white")
    ax.set_facecolor((0.14, 0.15, 0.17))
    fig.patch.set_facecolor((0.14, 0.15, 0.17))
    ax.tick_params(colors="white", length=0)
    for spine in ax.spines.values():
        spine.set_color((0.3, 0.3, 0.3))
    fig.tight_layout(pad=0.2)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    plt.close(fig)
    img = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
    return cv2.resize(img, (GRAPH_W, GRAPH_H))
def draw_panel(video, now, status, light, zoom, count, last_saved, confidence,
                recording, activity_img, manual_zoom):
    panel = np.full((VIEW_H, PANEL_W, 3), (35, 38, 43), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    def line(text, y, color=(238, 238, 238), size=0.55):
        cv2.putText(panel, text, (17, y + 2), font, size, (0, 0, 0), 3)
        cv2.putText(panel, text, (17, y), font, size, color, 1, cv2.LINE_AA)
    line("CCTV / PERSON", 40, (75, 222, 255), 0.68)
    line(now.strftime("%Y-%m-%d"), 76, size=0.5)
    line(now.strftime("%H:%M:%S"), 104, (255, 255, 255), 0.8)
    line("STATUS", 136, (180, 180, 180), 0.48)
    line(status, 162, (70, 225, 90) if count else (170, 170, 170))
    line(f"PEOPLE   {count}", 192)
    line(f"LIGHT    {light}", 218)
    zoom_text = f"ZOOM     {zoom:.1f}x" + (" (M)" if manual_zoom else "")
    line(zoom_text, 244)
    line(f"CONF     {confidence:.2f}", 270, (255, 210, 80))
    line("DETECT LOG", 296, (180, 180, 180), 0.46)
    graph_top = 302
    if activity_img is not None:
        panel[graph_top:graph_top + GRAPH_H, 17:17 + GRAPH_W] = activity_img
    if recording:
        line("REC ●", graph_top + GRAPH_H + 20, (0, 0, 255), 0.58)
    line("LAST SAVED", graph_top + GRAPH_H + 46, (180, 180, 180), 0.46)
    line(last_saved[:24], graph_top + GRAPH_H + 68, (230, 230, 230), 0.4)
    line("Q:quit S:save G:photo V:video", graph_top + GRAPH_H + 92, (150, 150, 150), 0.35)
    line("Click:toggle  Arrows:move", graph_top + GRAPH_H + 112, (150, 150, 150), 0.4)
    return np.hstack((video, panel))
def save_image(image, folder, now):
    path = folder / f"person_{now:%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image: {path}")
    print(f"Saved: {path}")
    return path.name
def list_saved_photos(folder):
    return sorted(folder.glob("person_*.jpg"))
def show_saved_photo(files, index):
    if not files:
        canvas = np.full((VIEW_H, VIEW_W, 3), (35, 38, 43), dtype=np.uint8)
        title = "No saved photos yet. Press R to refresh."
    else:
        photo = cv2.imread(str(files[index]))
        if photo is None:
            canvas = np.full((VIEW_H, VIEW_W, 3), (35, 38, 43), dtype=np.uint8)
            title = f"Cannot read: {files[index].name}"
        else:
            canvas, _ = fit_frame(photo)
            title = f"{index + 1}/{len(files)}  {files[index].name}"
    canvas[:45, :] = (35, 38, 43)
    canvas[-45:, :] = (35, 38, 43)
    cv2.putText(canvas, title[:72], (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "A: previous   D: next   R: refresh   X: close", (15, VIEW_H - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imshow(GALLERY_WIN, canvas)


def list_saved_videos(folder):
    return sorted(folder.glob("clip_*.avi"))


def show_saved_video(state):
    if state["frame"] is None:
        canvas = np.full((VIEW_H, VIEW_W, 3), (35, 38, 43), dtype=np.uint8)
    else:
        canvas, _ = fit_frame(state["frame"])
    files = state["files"]
    if files:
        title = f'{state["index"] + 1}/{len(files)}  {files[state["index"]].name}'
    else:
        title = "No saved videos yet"
    canvas[:44, :] = (35, 38, 43)
    canvas[-45:, :] = (35, 38, 43)
    cv2.putText(canvas, title, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.60, (255, 255, 255), 1, cv2.LINE_AA)
    controls = f'{state["status"]}    A/D: previous/next   Space: pause   R: refresh   X: close'
    cv2.putText(canvas, controls, (15, VIEW_H - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imshow(VIDEO_WIN, canvas)


def stop_saved_video(state):
    if state["cap"] is not None:
        state["cap"].release()
        state["cap"] = None


def advance_saved_video(state):
    cap = state["cap"]
    if cap is None or state["paused"]:
        return
    target = int((time.monotonic() - state["started"]) * state["fps"])
    if target < state["next_frame"]:
        return
    while state["next_frame"] < target:
        if not cap.grab():
            stop_saved_video(state)
            state["status"] = "END"
            show_saved_video(state)
            return
        state["next_frame"] += 1
    ok, frame = cap.read()
    if not ok:
        stop_saved_video(state)
        state["status"] = "END"
        show_saved_video(state)
        return
    state["frame"] = frame
    state["next_frame"] += 1
    state["status"] = "PLAY"
    show_saved_video(state)


def open_saved_video(state, index):
    stop_saved_video(state)
    state["frame"] = None
    state["index"] = index
    state["paused"] = False
    if not state["files"]:
        state["status"] = "EMPTY"
        show_saved_video(state)
        return
    cap = cv2.VideoCapture(str(state["files"][index]))
    if not cap.isOpened():
        cap.release()
        state["status"] = "CANNOT OPEN"
        show_saved_video(state)
        return
    state["cap"] = cap
    fps = cap.get(cv2.CAP_PROP_FPS)
    state["fps"] = fps if math.isfinite(fps) and fps > 0 else 20.0
    state["started"] = time.monotonic()
    state["next_frame"] = 0
    advance_saved_video(state)
def open_camera(source, width=1280, height=720, fps=30):
    # USB cameras use Linux V4L2; network streams keep the original backend.
    is_usb = isinstance(source, int) or str(source).startswith("/dev/")
    if is_usb:
        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        return None
    if is_usb:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("Camera opened")
    print(f"Capture: {capture.get(cv2.CAP_PROP_FRAME_WIDTH):.0f} x "
          f"{capture.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, "
          f"{capture.get(cv2.CAP_PROP_FPS):.1f} FPS (reported by backend)")
    return capture
def nothing(_value):
    pass
def plot_detection_log(detection_log, folder):
    if not detection_log:
        print("감지 기록이 없어 통계 그래프를 생성하지 않았습니다.")
        return
    plt.figure(figsize=(8, 4))
    plt.hist(detection_log, bins=min(30, max(5, len(detection_log) // 2)),
             color="tomato", edgecolor="black")
    plt.title("Person Detection Activity Log")
    plt.xlabel("Time since start (sec)")
    plt.ylabel("Detection Count")
    plt.tight_layout()
    out_path = folder / "activity_log.png"
    plt.savefig(out_path)
    plt.close()
    print("감지 통계 그래프 저장 완료")
def main():
    parser = argparse.ArgumentParser(description="InnoMaker USB / Wi-Fi person CCTV")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--camera", default="/dev/video2",
                              help="USB camera device path or index (default: /dev/video2)")
    source_group.add_argument("--url", help="Optional phone camera MJPEG stream URL")
    parser.add_argument("--width", type=int, default=1280, help="USB capture width")
    parser.add_argument("--height", type=int, default=720, help="USB capture height")
    parser.add_argument("--fps", type=int, default=30, help="Requested USB capture FPS")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO detection weights")
    parser.add_argument("--output", type=Path, default=Path("captures"),
                        help="Folder where detected snapshots/clips/graphs are stored")
    parser.add_argument("--confidence", type=float, default=0.50,
                        help="Initial detection confidence (adjustable live via trackbar)")
    parser.add_argument("--cooldown", type=float, default=10,
                        help="Minimum seconds between automatic captures")
    parser.add_argument("--record-idle", type=float, default=3.0,
                        help="Seconds without a person before auto-recording stops")
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or args.cooldown < 0:
        parser.error("confidence must be in (0, 1] and cooldown must be >= 0")
    if min(args.width, args.height, args.fps) <= 0:
        parser.error("width, height and fps must be positive")
    source = args.url if args.url else args.camera
    if not args.url and source.isdecimal():
        source = int(source)
    args.output.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(args.model)
    capture = open_camera(source, args.width, args.height, args.fps)
    if capture is None:
        if args.url:
            hint = "check phone app and Wi-Fi"
        else:
            hint = "check v4l2-ctl --list-devices, camera permissions, and close guvcview"
        raise SystemExit(f"Cannot open camera ({hint})")
    cv2.namedWindow(TRACKBAR_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar(TRACKBAR_NAME, TRACKBAR_WIN,
                        int(args.confidence * 100), 100, nothing)
    mouse_state = {"manual_box": None, "view_left": 0,
                   "view_top": 0, "view_zoom": 1.0}
    cv2.setMouseCallback(TRACKBAR_WIN, on_mouse_click, mouse_state)
    center = (VIEW_W / 2, VIEW_H / 2)
    zoom = 1.0
    gamma = 1.0
    consecutive = 0
    last_capture_at = -float("inf")
    last_saved = "None"
    video_writer = None
    video_idle_since = None
    start_time = time.monotonic()
    detection_log = []
    gallery_open = False
    gallery_files = []
    gallery_index = 0
    video_open = False
    video_state = {"files": [], "index": 0, "cap": None, "frame": None,
                   "fps": 20.0, "started": 0.0, "next_frame": 0,
                   "paused": False, "paused_at": 0.0, "status": "EMPTY"}
    activity_history = deque(maxlen=200)
    frame_times = deque(maxlen=20)
    activity_img = render_activity_plot(activity_history)
    frame_counter = 0
    try:
        while True:
            if capture is None:
                if cv2.waitKey(1000) & 0xFF in (ord("q"), 27):
                    break
                capture = open_camera(source, args.width, args.height, args.fps)
                if capture is None:
                    continue
            ok, raw = capture.read()
            if not ok or raw is None:
                print("Camera connection lost. Reconnecting...")
                capture.release()
                capture = None
                consecutive = 0
                video_idle_since = None
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                frame_times.clear()
                if cv2.waitKey(1000) & 0xFF in (ord("q"), 27):
                    break
                capture = open_camera(source, args.width, args.height, args.fps)
                if capture is None:
                    continue
                continue
            trackbar_val = max(1, cv2.getTrackbarPos(TRACKBAR_NAME, TRACKBAR_WIN))
            frame_times.append(time.monotonic())
            confidence = trackbar_val / 100.0
            now = datetime.now().astimezone()
            bright, gamma, light = correct_brightness(raw, gamma)
            frame, (pad_x, pad_y, image_w, image_h) = fit_frame(bright)
            results = model.predict(bright, classes=[0], conf=confidence,
                                    imgsz=640, verbose=False)
            boxes = results[0].boxes
            count = len(boxes) if boxes is not None else 0
            manual_zoom = mouse_state["manual_box"] is not None
            view_offset = (0, 0)
            if not count:
                consecutive = 0
            if count:
                consecutive += 1
                detection_log.append(time.monotonic() - start_time)
                coords = boxes.xyxy.cpu().numpy()
                areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
                x1, y1, x2, y2 = coords[int(np.argmax(areas))]
                scale_x = image_w / raw.shape[1]
                scale_y = image_h / raw.shape[0]
                box = (int(x1 * scale_x + pad_x), int(y1 * scale_y + pad_y),
                       int(x2 * scale_x + pad_x), int(y2 * scale_y + pad_y))
                zoom_target = mouse_state["manual_box"] if manual_zoom else box
                frame, center, zoom, offset = zoom_to_person(frame, zoom_target, center, zoom)
                view_offset = offset
                left, top = offset
                zx1 = int((box[0] - left) * zoom)
                zy1 = int((box[1] - top) * zoom)
                zx2 = int((box[2] - left) * zoom)
                zy2 = int((box[3] - top) * zoom)
                cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 235, 90), 2)
                status = "PERSON DETECTED" if consecutive >= 2 else "CHECKING..."
                video_idle_since = None
            elif manual_zoom:
                frame, center, zoom, view_offset = zoom_to_person(
                    frame, mouse_state["manual_box"], center, zoom)
                status = "MANUAL ZOOM"
                if video_idle_since is None:
                    video_idle_since = time.monotonic()
            else:
                center = (center[0] * 0.75 + VIEW_W / 2 * 0.25,
                          center[1] * 0.75 + VIEW_H / 2 * 0.25)
                zoom = zoom * 0.75 + 0.25
                if zoom > 1.01:
                    frame, center, zoom, view_offset = zoom_to_person(
                        frame, (0, 0, VIEW_W, VIEW_H), center, zoom)
                status = "MONITORING"
                if video_idle_since is None:
                    video_idle_since = time.monotonic()
            activity_history.append(1 if count else 0)
            frame_counter += 1
            if frame_counter % GRAPH_EVERY == 0:
                activity_img = render_activity_plot(activity_history)
            if consecutive >= 2 and video_writer is None:
                clip_path = args.output / f"clip_{now:%Y%m%d_%H%M%S_%f}.avi"
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                duration = frame_times[-1] - frame_times[0] if len(frame_times) > 1 else 0
                record_fps = ((len(frame_times) - 1) / duration if duration > 0 else 20.0)
                record_fps = float(np.clip(record_fps, 1.0, 30.0))
                writer = cv2.VideoWriter(str(clip_path), fourcc, record_fps,
                                         (VIEW_W + PANEL_W, VIEW_H))
                if writer.isOpened():
                    video_writer = writer
                    print(f"[REC] 녹화 시작: {clip_path.name}")
                else:
                    writer.release()
                    print("[REC] 녹화 파일을 열지 못했습니다.")
            elif video_writer is not None and video_idle_since is not None \
                    and time.monotonic() - video_idle_since >= args.record_idle:
                video_writer.release()
                video_writer = None
                video_idle_since = None
                print("[REC] 녹화 종료")
            recording = video_writer is not None
            image = draw_panel(frame, now, status, light, zoom, count, last_saved,
                               confidence, recording, activity_img, manual_zoom)
            if recording:
                video_writer.write(image)
            if consecutive >= 2 and time.monotonic() - last_capture_at >= args.cooldown:
                last_saved = save_image(image, args.output, now)
                last_capture_at = time.monotonic()
                image = draw_panel(frame, now, status, light, zoom, count, last_saved,
                                   confidence, recording, activity_img, manual_zoom)
            mouse_state["view_left"], mouse_state["view_top"] = view_offset
            mouse_state["view_zoom"] = zoom
            cv2.imshow(TRACKBAR_WIN, image)
            raw_key = cv2.waitKeyEx(1)
            key = raw_key & 0xFF if raw_key >= 0 else -1
            if not gallery_open and not video_open and mouse_state["manual_box"] is not None:
                direction = ARROW_KEYS.get(raw_key)
                if direction is not None:
                    mouse_state["manual_box"] = move_manual_box(
                        mouse_state["manual_box"], direction)
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                last_saved = save_image(image, args.output, now)
            if key == ord("g") and not gallery_open:
                if video_open:
                    stop_saved_video(video_state)
                    cv2.destroyWindow(VIDEO_WIN)
                    video_open = False
                gallery_files = list_saved_photos(args.output)
                gallery_index = max(0, len(gallery_files) - 1)
                cv2.namedWindow(GALLERY_WIN, cv2.WINDOW_NORMAL)
                show_saved_photo(gallery_files, gallery_index)
                gallery_open = True
            elif gallery_open and key == ord("x"):
                cv2.destroyWindow(GALLERY_WIN)
                gallery_open = False
            elif gallery_open and key == ord("r"):
                selected = gallery_files[gallery_index] if gallery_files else None
                gallery_files = list_saved_photos(args.output)
                gallery_index = (gallery_files.index(selected)
                                 if selected in gallery_files else max(0, len(gallery_files) - 1))
                show_saved_photo(gallery_files, gallery_index)
            elif gallery_open and gallery_files and key in (ord("a"), ord("d")):
                step = -1 if key == ord("a") else 1
                gallery_index = (gallery_index + step) % len(gallery_files)
                show_saved_photo(gallery_files, gallery_index)
            if key == ord("v") and not video_open:
                if gallery_open:
                    cv2.destroyWindow(GALLERY_WIN)
                    gallery_open = False
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                video_state["files"] = list_saved_videos(args.output)
                cv2.namedWindow(VIDEO_WIN, cv2.WINDOW_NORMAL)
                video_open = True
                open_saved_video(video_state, max(0, len(video_state["files"]) - 1))
            elif video_open and key == ord("x"):
                stop_saved_video(video_state)
                cv2.destroyWindow(VIDEO_WIN)
                video_open = False
            elif video_open and key == ord("r"):
                selected = (video_state["files"][video_state["index"]]
                            if video_state["files"] else None)
                video_state["files"] = list_saved_videos(args.output)
                if video_writer is not None:
                    video_state["files"] = [p for p in video_state["files"] if p != clip_path]
                files = video_state["files"]
                index = files.index(selected) if selected in files else max(0, len(files) - 1)
                open_saved_video(video_state, index)
            elif video_open and video_state["files"] and key in (ord("a"), ord("d")):
                step = -1 if key == ord("a") else 1
                index = (video_state["index"] + step) % len(video_state["files"])
                open_saved_video(video_state, index)
            elif video_open and video_state["files"] and key == ord(" "):
                if video_state["cap"] is None:
                    open_saved_video(video_state, video_state["index"])
                elif video_state["paused"]:
                    video_state["started"] += time.monotonic() - video_state["paused_at"]
                    video_state["paused"] = False
                    video_state["status"] = "PLAY"
                    show_saved_video(video_state)
                else:
                    video_state["paused"] = True
                    video_state["paused_at"] = time.monotonic()
                    video_state["status"] = "PAUSE"
                    show_saved_video(video_state)
            if video_open:
                advance_saved_video(video_state)
                try:
                    if cv2.getWindowProperty(VIDEO_WIN, cv2.WND_PROP_VISIBLE) < 1:
                        stop_saved_video(video_state)
                        video_open = False
                except cv2.error:
                    stop_saved_video(video_state)
                    video_open = False
            if gallery_open:
                try:
                    if cv2.getWindowProperty(GALLERY_WIN, cv2.WND_PROP_VISIBLE) < 1:
                        gallery_open = False
                except cv2.error:
                    gallery_open = False
    finally:
        stop_saved_video(video_state)
        if capture is not None:
            capture.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        plot_detection_log(detection_log, args.output)
if __name__ == "__main__":
    main()
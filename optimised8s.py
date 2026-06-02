import threading

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Load the YOLOv8s model once and move it to the GPU when one is available.
model = YOLO('yolov8s.pt')
if torch.cuda.is_available():
    model.to('cuda')

# Sample inputs (relative to the project root). Override as needed.
image_path = 'S3.png'
video_path = 'track.mp4'

WINDOW = 'YOLOv8 Detection'

# --- Class filtering ---------------------------------------------------------
# Look-ups built from the loaded model (yolov8s ships with the 80 COCO classes).
CLASS_NAMES = model.names                       # {0: 'person', 1: 'bicycle', ...}
NAME_TO_ID = {name.lower(): i for i, name in CLASS_NAMES.items()}

# Active filter: a list of class ids to keep, or None to detect everything.
# YOLO accepts `classes=None` (all) or `classes=[ids...]` directly on the call.
selected_class_ids = None


def filter_summary():
    """Human-readable description of what is currently being detected."""
    if not selected_class_ids:
        return "all classes"
    return ", ".join(CLASS_NAMES[i] for i in selected_class_ids)


def _window_closed(name):
    """Return True if the user closed the window with the title-bar [X]."""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def detect_from_image(path):
    """Run detection on a single image and show it until a key/✕ is pressed."""
    image = cv2.imread(path)
    if image is None:
        print(f"Error: unable to read image '{path}'.")
        return

    annotated = model(image, classes=selected_class_ids, verbose=False)[0].plot()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 600)
    cv2.imshow(WINDOW, annotated)
    # Poll instead of waitKey(0) so the window stays responsive to 'q'/ESC/[X].
    while True:
        if (cv2.waitKey(50) & 0xFF) in (ord('q'), 27) or _window_closed(WINDOW):
            break
    cv2.destroyAllWindows()


def _run_stream(cap):
    """Shared video/webcam loop.

    The window ALWAYS stays responsive even though CPU inference is slow:
    a background worker reads frames and runs the model, publishing the most
    recent annotated frame. The MAIN thread only displays that frame and
    listens for keys. GUI calls must stay on the main thread, and decoupling
    them from the slow inference is exactly what lets 'q' stop it instantly.
    """
    state = {"frame": None, "stop": False}
    lock = threading.Lock()

    def worker():
        while not state["stop"]:
            ret, frame = cap.read()
            if not ret:                       # end of the video stream
                break
            frame = cv2.resize(frame, (640, 480))
            annotated = model(frame, classes=selected_class_ids, verbose=False)[0].plot()
            with lock:
                state["frame"] = annotated
        state["stop"] = True                  # tell the main loop we're done

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 600)
    # Paint a placeholder so the window is actually realised on screen before
    # the first (slow) detection arrives. Without this, the window-closed check
    # below can misfire on a not-yet-painted window and exit instantly.
    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder, "Starting detection...", (130, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imshow(WINDOW, placeholder)
    cv2.waitKey(1)
    try:
        while not state["stop"]:
            with lock:
                frame = state["frame"]
            if frame is not None:
                cv2.imshow(WINDOW, frame)
            # ~15 ms polling keeps quitting snappy regardless of inference time.
            if (cv2.waitKey(15) & 0xFF) in (ord('q'), 27) or _window_closed(WINDOW):
                break
    finally:
        state["stop"] = True
        worker_thread.join(timeout=1.0)
        cap.release()
        cv2.destroyAllWindows()


def detect_from_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error: cannot open video '{path}'.")
        return
    _run_stream(cap)


def detect_from_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam.")
        return
    _run_stream(cap)


def print_class_names():
    """List every available class id and name (handy when picking a filter)."""
    print("\nAvailable classes:")
    ids = sorted(CLASS_NAMES)
    # Print in two columns to keep the long COCO list compact.
    half = (len(ids) + 1) // 2
    for left, right in zip(ids[:half], ids[half:] + [None]):
        line = f"  {left:>2} {CLASS_NAMES[left]:<16}"
        if right is not None:
            line += f"  {right:>2} {CLASS_NAMES[right]}"
        print(line)


def configure_classes():
    """Let the user restrict detection to a subset of the 80 COCO classes."""
    global selected_class_ids
    while True:
        print(f"\nCurrently detecting: {filter_summary()}")
        print("Enter class names separated by commas (e.g. person, car, dog).")
        print("  'all'  -> detect everything    'list' -> show all class names"
              "    Enter -> keep current")
        try:
            raw = input("Classes> ").strip()
        except EOFError:
            return
        if not raw:
            return
        low = raw.lower()
        if low == 'list':
            print_class_names()
            continue
        if low == 'all':
            selected_class_ids = None
            print("Filter cleared — detecting all classes.")
            return
        wanted, unknown = [], []
        for token in raw.split(','):
            name = token.strip().lower()
            if not name:
                continue
            if name in NAME_TO_ID:
                cid = NAME_TO_ID[name]
                if cid not in wanted:
                    wanted.append(cid)
            else:
                unknown.append(token.strip())
        if unknown:
            print("Unknown class name(s):", ", ".join(unknown), "(try 'list')")
        if wanted:
            selected_class_ids = wanted
            print("Now detecting:", filter_summary())
            return
        print("No valid classes entered — try again.")


def get_user_choice():
    """Print the menu (with the live class filter) once, then return a choice.

    On bad input we only re-ask the one-line prompt instead of reprinting the
    whole menu, so the console stays tidy.
    """
    print(
        "\n=== Real-Time Object Detection (YOLOv8) ===\n"
        "  [1] Image        - detect on the sample image\n"
        "  [2] Video        - detect on a video file\n"
        "  [3] Live Camera  - detect from your webcam\n"
        f"  [4] Classes      - choose objects to detect (now: {filter_summary()})\n"
        "  [q] Quit\n"
        "Tip: inside the window, press 'q' or ESC (or click [X]) to stop."
    )
    while True:
        try:
            choice = input("Select an option (1/2/3/4/q): ").strip().lower()
        except EOFError:                       # e.g. piped/closed stdin
            return 'q'
        if choice in ('1', '2', '3', '4', 'q'):
            return choice
        print("Invalid choice — please enter 1, 2, 3, 4, or q.")


def main():
    """Loop the menu so the user can run as many detections as they like;
    only 'q' (or Ctrl-C) leaves the program."""
    actions = {
        '1': lambda: detect_from_image(image_path),
        '2': lambda: detect_from_video(video_path),
        '3': detect_from_webcam,
        '4': configure_classes,
    }
    try:
        while True:
            choice = get_user_choice()
            if choice == 'q':
                print("Bye!")
                return
            try:
                actions[choice]()
            finally:
                cv2.destroyAllWindows()       # always clean up before re-showing the menu
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

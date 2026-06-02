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

    annotated = model(image, verbose=False)[0].plot()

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
            annotated = model(frame, verbose=False)[0].plot()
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


def get_user_choice():
    """Show the menu and return a validated choice (re-asks on bad input)."""
    menu = (
        "\n=== Real-Time Object Detection (YOLOv8) ===\n"
        "  [1] Image        - detect on the sample image\n"
        "  [2] Video        - detect on a video file\n"
        "  [3] Live Camera  - detect from your webcam\n"
        "  [q] Quit\n"
        "Tip: inside the window, press 'q' or ESC (or click [X]) to stop.\n"
    )
    while True:
        print(menu)
        choice = input("Select an option (1/2/3/q): ").strip().lower()
        if choice in ('1', '2', '3', 'q'):
            return choice
        print("Invalid choice — please enter 1, 2, 3, or q.")


def main():
    choice = get_user_choice()
    if choice == 'q':
        print("Bye!")
        return
    try:
        if choice == '1':
            detect_from_image(image_path)
        elif choice == '2':
            detect_from_video(video_path)
        elif choice == '3':
            detect_from_webcam()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

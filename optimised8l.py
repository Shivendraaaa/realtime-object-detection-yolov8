import cv2
import sys
import torch
import threading
from queue import Queue
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from concurrent.futures import ThreadPoolExecutor

# Load the YOLOv8l model and move to GPU if available
model = YOLO('yolov8l.pt')
if torch.cuda.is_available():
    model.to('cuda')
# Initialize DeepSORT
deepsort = DeepSort(max_age=30, nn_budget=100)

# Sample inputs (relative to the project root). Override as needed.
image_path = 'S3.png'
video_path = 'track.mp4'

def detect_from_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to read image from {image_path}")
        return
    image = cv2.resize(image, (416, 416))
    results = model(image)

    detections = []
    for det in results[0].boxes:
        x1, y1, x2, y2 = map(int, det.xyxy[0].tolist())
        confidence = float(det.conf.item())
        width = x2 - x1
        height = y2 - y1
        detections.append([x1, y1, width, height, confidence])

    tracks = deepsort.update_tracks(detections, frame=image)

    annotated_image = results[0].plot()
    for track in tracks:
        if track.is_confirmed():
            x1, y1, x2, y2 = map(int, track.to_tlbr())
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_image, f"ID: {track.track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.namedWindow('YOLOv8 Detection - Image', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('YOLOv8 Detection - Image', 800, 600)
    cv2.imshow('YOLOv8 Detection - Image', annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def async_video_processing(cap):
    frame_queue = Queue(maxsize=5)
    stop_flag = threading.Event()

    def read_frames():
        while cap.isOpened() and not stop_flag.is_set():
            ret, frame = cap.read()
            if not ret:
                stop_flag.set()
                break
            frame = cv2.resize(frame, (416, 416))
            if not frame_queue.full():
                frame_queue.put(frame)

    def process_frames():
     cv2.namedWindow('YOLOv8 Detection - Video', cv2.WINDOW_NORMAL)
     cv2.resizeWindow('YOLOv8 Detection - Video', 800, 600)

    while not stop_flag.is_set() or not frame_queue.empty():
        if not frame_queue.empty():
            frame = frame_queue.get()
            with ThreadPoolExecutor() as executor:
                future_results = executor.submit(model, frame)
                results = future_results.result()

            detections = []
            for det in results[0].boxes:
                x1, y1, x2, y2 = map(int, det.xyxy[0].tolist())
                width = x2 - x1
                height = y2 - y1
                confidence = float(det.conf.item())
                detections.append([x1, y1, width, height, confidence])

            # Make sure detections are in the correct format for DeepSORT
            if len(detections) > 0 and len(detections[0]) == 5:
                tracks = deepsort.update_tracks(detections, frame=frame)

                annotated_frame = frame.copy()
                for track in tracks:
                    if track.is_confirmed():
                        x1, y1, x2, y2 = map(int, track.to_tlbr())
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(annotated_frame, f"ID: {track.track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                cv2.imshow('YOLOv8 Detection - Video', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_flag.set()
                break

    read_thread = threading.Thread(target=read_frames)
    process_thread = threading.Thread(target=process_frames)

    read_thread.start()
    process_thread.start()

    read_thread.join()
    process_thread.join()

    cap.release()
    cv2.destroyAllWindows()

def detect_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    async_video_processing(cap)

def detect_from_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return
    async_video_processing(cap)

def get_user_choice():
    print("Choose the detection source:")
    print("1. Image")
    print("2. Video")
    print("3. Live Camera")
    print("Note: Press 'q' to stop video or live detection")
    return input("Enter your choice (1/2/3): ")

def main():
    choice = get_user_choice()

    try:
        if choice == '1':
            detect_from_image(image_path)
        elif choice == '2':
            detect_from_video(video_path)
        elif choice == '3':
            detect_from_webcam()
        else:
            print("Invalid choice. Exiting.")
            sys.exit()
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

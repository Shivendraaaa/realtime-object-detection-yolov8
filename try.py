import cv2
import sys
import torch
import threading
from queue import Queue
from ultralytics import YOLO

# Load the YOLOv8 model and move to GPU if available
model = YOLO('yolov8s.pt')
if torch.cuda.is_available():
    model.to('cuda')

# Sample inputs (relative to the project root). Override as needed.
image_path = 'S3.png'
video_path = 'track.mp4'

def draw_boxes_with_confidence(image, results):
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get bounding box coordinates
            confidence = box.conf[0]  # Confidence score
            class_id = int(box.cls[0])  # Class ID

            # Assuming you have a list of class names
            class_names = model.names  # This should be provided by your model
            label = f"{class_names[class_id]} {confidence * 100:.2f}%"  # Class name and confidence
            
            # Draw the bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw the label with confidence percentage
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return image

def detect_from_image(image_path):
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to read image from {image_path}")
        return
    
    # Resize for faster processing (optional)
    image = cv2.resize(image, (640, 480))
    
    # Perform object detection
    results = model(image)
    
    # Draw bounding boxes with confidence percentages and class names
    annotated_image = draw_boxes_with_confidence(image, results)
    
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
                break
            frame = cv2.resize(frame, (640, 480))  # Resize for faster processing (optional)
            if not frame_queue.full():
                frame_queue.put(frame)

    def process_frames():
        cv2.namedWindow('YOLOv8 Detection - Video', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('YOLOv8 Detection - Video', 800, 600)

        while not stop_flag.is_set():
            if not frame_queue.empty():
                frame = frame_queue.get()
                results = model(frame)
                annotated_frame = draw_boxes_with_confidence(frame, results)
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
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    async_video_processing(cap)

def detect_from_webcam():
    # Open the default camera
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

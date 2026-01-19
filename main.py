import cv2
import torch
import numpy as np
import tkinter as tk
from tkinter import filedialog
from sort_module import Sort

# ---------------------- Load YOLOv5 Model ----------------------
print("Loading YOLOv5 model...")
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)
print("✅ Model loaded successfully!")


# ---------------------- File Chooser ----------------------
def choose_video_file():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select a video file",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")]
    )
    return file_path


# ---------------------- Main Processing Function ----------------------
def process_video(source, mode):
    cap = cv2.VideoCapture(source)
    tracker = Sort()

    if mode == "vehicle":
        target_classes = ['car', 'bus', 'truck', 'motorbike']
    else:
        target_classes = ['person', 'cell phone', 'book', 'laptop', 'remote', 'keyboard', 'mouse', 'cup', 'bottle']

    object_count = {cls: 0 for cls in target_classes}
    tracked_ids = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection
        results = model(frame)
        detections = results.pred[0].cpu().numpy()

        dets_to_sort = []
        for *xyxy, conf, cls in detections:
            label = model.names[int(cls)]
            if label in target_classes and conf > 0.4:
                x1, y1, x2, y2 = map(int, xyxy)
                dets_to_sort.append([x1, y1, x2, y2, conf])

        dets_to_sort = np.array(dets_to_sort) if len(dets_to_sort) > 0 else np.empty((0, 5))
        tracked_objects = tracker.update(dets_to_sort)

        # Draw tracked boxes
        for *bbox, obj_id in tracked_objects:
            x1, y1, x2, y2 = map(int, bbox)
            cls_name = None
            for *xyxy, conf, cls in detections:
                label = model.names[int(cls)]
                if label in target_classes:
                    bx1, by1, bx2, by2 = map(int, xyxy)
                    iou = max(0, min(x2, bx2) - max(x1, bx1)) * max(0, min(y2, by2) - max(y1, by1))
                    if iou > 0:
                        cls_name = label
                        break

            if cls_name:
                color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{cls_name.upper()} ID:{int(obj_id)}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if int(obj_id) not in tracked_ids:
                    object_count[cls_name] += 1
                    tracked_ids.add(int(obj_id))

        # Live count overlay
        y_offset = 30
        for cls, count in object_count.items():
            cv2.putText(frame, f"{cls.upper()}: {count}",
                        (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
            y_offset += 30

        cv2.imshow(f"{mode.capitalize()} Tracking and Counting", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\nFinal {mode.capitalize()} Counts:")
    for cls, count in object_count.items():
        print(f"{cls}: {count}")


# ---------------------- Main Menu ----------------------
if __name__ == "__main__":
    print("\n========= MAIN MENU =========")
    print("1. Vehicle Detection & Tracking")
    print("2. Daily Object Detection & Tracking")
    print("==============================")
    mode_choice = input("Enter choice (1 or 2): ").strip()

    if mode_choice == "1":
        mode = "vehicle"
    elif mode_choice == "2":
        mode = "object"
    else:
        print("❌ Invalid choice. Exiting.")
        exit()

    # Input choice inside mode
    print("\nSelect input source:")
    print("1. Upload a video file")
    print("2. Use live webcam feed")
    input_choice = input("Enter choice (1 or 2): ").strip()

    if input_choice == "1":
        video_file = choose_video_file()
        if video_file:
            process_video(video_file, mode)
        else:
            print("❌ No video selected. Exiting.")
    elif input_choice == "2":
        print("📷 Starting webcam feed...")
        process_video(0, mode)
    else:
        print("❌ Invalid choice. Exiting.")

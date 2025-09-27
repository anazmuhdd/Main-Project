import os
import cv2
from ultralytics import YOLO

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
video_path = 'test_video.mp4'  # Replace with your video file
model_path = os.path.join(BASE_DIR, '..', 'obj1.pt')       # Replace with your trained model path
output_video_path = 'inference_output.mp4'

# === Load model ===
model = YOLO(model_path)
print("Model loaded")
print("Class names:", model.names)

# === Detection threshold ===
threshold = 0.0

# === Read input video ===
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video file")
    exit()

# === Get video properties for output ===
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# === Output video writer ===
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

# === Process each frame ===
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    for box in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = box
        if score >= threshold:
            label = results.names[int(class_id)]
            print(f"Detected: {label} ({score:.2f})")

            # Draw bounding box and label
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {score:.2f}", (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    out.write(frame)

# === Release resources ===
cap.release()
out.release()
print(f"✅ Video inference completed. Output saved to: {output_video_path}")

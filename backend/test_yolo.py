from ultralytics import YOLO

# Load pre-trained YOLOv8 model
model = YOLO("yolov8n.pt")  # 'n' = nano (smallest, fastest)

# Test with a sample image from URL
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True,
    conf=0.5
)

# Print what was detected
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        confidence = float(box.conf[0])
        print(f"Detected: {class_name} ({confidence:.2%})")

print("\n✅ YOLOv8 is working! Check 'runs/detect/' folder for output image.")
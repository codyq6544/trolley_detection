from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI(
    title="SmartTrolley Vision System",
    description="AI-Powered Trolley Detection for Retail Loss Prevention",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLOv8 model once at startup
model = YOLO("yolov8n.pt")

@app.get("/")
def home():
    return {"message": "SmartTrolley API is running!"}

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "SmartTrolley Vision System"}

@app.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    """
    Upload an image and detect objects using YOLOv8
    """
    # Read uploaded file
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Run detection
    results = model.predict(source=image, conf=0.5)
    
    # Extract detections
    detections = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            confidence = float(box.conf[0])
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            
            detections.append({
                "class": class_name,
                "confidence": round(confidence * 100, 2),
                "bbox": bbox
            })
    
    # Check if items detected (for trolley alert)
    has_items = len(detections) > 0
    
    return {
        "success": True,
        "items_detected": len(detections),
        "alert": has_items,
        "detections": detections
    }
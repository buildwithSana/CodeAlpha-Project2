import cv2
from ultralytics import YOLO

def run_detector():
    # Load YOLOv8 model (Nano version for speed)
    model = YOLO("yolov8n.pt")

    # Open laptop webcam (0 = default cam)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        # Run YOLO detection
        results = model(frame)

        # Annotate frame
        annotated_frame = results[0].plot()

        # Display result
        cv2.imshow("Real-Time Object Detection", annotated_frame)

        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_detector()

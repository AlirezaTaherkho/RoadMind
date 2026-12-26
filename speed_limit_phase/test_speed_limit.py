from ultralytics import YOLO
import onnxruntime as ort
import cv2 as cv
from pathlib import Path
import time




model = YOLO(r"C:\Users\Administrator\Desktop\street data\project\speed_limit_phase\weights\best_openvino_model")
def yolo_evaluation(model):
    def show_names_format(metrics):
        text = ""
        standard_length = 14
        for i in list(metrics.names.values()):
            text_length = len(i)
            space_needed = (standard_length - text_length) // 2
            text += f"{' ' * space_needed}{i}{' ' * space_needed}"
            if standard_length > 12:
                standard_length -= 2
        return text

    metrics = model.val(data=r"C:\Users\Administrator\Desktop\New folder (3)\yolo_test\data.yaml", name="results")

    print("               metrics:         50-95               50                75")
    print("Metrics for tuned:       ", metrics.box.map, metrics.box.map50, metrics.box.map75)
    print()
    print("                      Class names :  ", show_names_format(metrics))
    print("Metrics for 30Epochs   (mAPs50-95): ", metrics.box.maps)







def visual_test(model):
    image_folder = Path(r"C:\Users\Administrator\Desktop\New folder (3)\test_images")
    supported_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    image_paths = sorted(
        (path for path in image_folder.iterdir()
        if path.suffix.lower() in supported_extensions),
        key=lambda path: path.name.lower(),
    )

    for image_path in image_paths:
        frame = cv.imread(str(image_path))

        if frame is None:
            print(f"Could not read: {image_path}")
            continue

        results = model.predict(source=frame, conf=0.5, verbose=False)
        annotated_frame = results[0].plot()
        annotated_frame = cv.resize(annotated_frame, (512,512))

        r = results[0]
        print(r.boxes.cls)
        cv.imshow(f"Prediction - {image_path.name}", annotated_frame)
        

        key = cv.waitKey(0) & 0xFF
        cv.destroyWindow(f"Prediction - {image_path.name}")

        if key == ord("q"):
            break

    cv.destroyAllWindows()





def video_test(model, video_path):
    capture = cv.VideoCapture(video_path)

    if not capture.isOpened():
        print(f"Could not open video: {video_path}")
        return

    fps = capture.get(cv.CAP_PROP_FPS)
    frame_count = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    processed_frames = 0

    start_time = time.perf_counter()
    print(f"Video start time: {time.strftime('%H:%M:%S')}")

    while True:
        success, frame = capture.read()
        if not success:
            break

        processed_frames += 1
        frame = cv.resize(frame, (128,128))
        results = model.predict(source=frame, conf=0.5, verbose=False)
        annotated_frame = results[0].plot()

        elapsed = time.perf_counter() - start_time
        cv.putText(
            annotated_frame,
            f"Elapsed: {elapsed:.2f} s",
            (15, 30),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv.LINE_AA,
        )

        annotated_frame = cv.resize(annotated_frame, (512,512))
        cv.imshow("Video Prediction", annotated_frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            print("Stopped by user.")
            break

    consumed_time = time.perf_counter() - start_time

    capture.release()
    cv.destroyAllWindows()

    print(f"Video end time: {time.strftime('%H:%M:%S')}")
    print(f"Frames processed: {processed_frames}/{frame_count}")
    print(f"Consumed time: {consumed_time:.2f} seconds")

    if fps > 0:
        print(f"Video duration: {frame_count / fps:.2f} seconds")



#model.export(format="onnx", imgsz=128, dynamic=False, batch=1, simplify=True, half=True)



yolo_evaluation(model)
visual_test(model)
video_test(model, r"C:\Users\Administrator\Desktop\street data\videos\1220.mp4")


















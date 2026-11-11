from ultralytics import YOLO
import os
import cv2 as cv

model = YOLO(r"C:\Users\Administrator\Desktop\street data\project\model_results\yolo26s_sings_added\weights\best.pt")

path = r"C:\Users\Administrator\Desktop\street data\videos"
video_files = os.listdir(path)



for i in video_files:
    video_path = os.path.join(path, i)

    results = model(video_path, stream=True)

    for result in results:
        annotated_frame = result.plot()
        cv.imshow("Annotated Video", annotated_frame)
            
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

cv.destroyAllWindows()







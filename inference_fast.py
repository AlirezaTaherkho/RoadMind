from ultralytics import YOLO
import joblib
import torch
import torch.nn as nn
import os
import cv2 as cv
import time


class ModelLoader:
    def __init__(self, tlm_adrs, ntm_adrs, odm_adrs):
        self.tlm_adrs = tlm_adrs
        self.ntm_adrs = ntm_adrs
        self.odm_adrs = odm_adrs

    def object_detection_model(self):
        return YOLO(self.odm_adrs, task="detect")

    def traffic_light_model(self):
        traffic_light_dict = joblib.load(self.tlm_adrs)
        return (
            traffic_light_dict["model"],
            traffic_light_dict["classes"],
            traffic_light_dict["image_size"],
        )

    def no_turn_model(self):
        global device
        device = "cuda" if torch.cuda.is_available() else "cpu"

        class Net(nn.Module):
            def __init__(self):
                super().__init__()

                self.conv1 = nn.Sequential(nn.ZeroPad2d(1), nn.Conv2d(3,32,3), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2,2))
                self.conv2 = nn.Sequential(nn.ZeroPad2d(1), nn.Conv2d(32,64,3), nn.BatchNorm2d(64), nn.LeakyReLU(), nn.MaxPool2d(2,2))
                self.conv3 = nn.Sequential(nn.Conv2d(64,128,3), nn.BatchNorm2d(128), nn.LeakyReLU(), nn.MaxPool2d(2,2))
                self.dropout = nn.Dropout1d(0.2)
                self.fc1 = nn.Sequential(nn.Flatten(), nn.Linear(128*24*24, 128), nn.ReLU())
                self.fc2 = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
                self.fc3 = nn.Sequential(nn.Linear(64, 4))

            def forward(self, x):
                x = self.conv1(x)
                x = self.conv2(x)        
                x = self.conv3(x)
                x = self.fc1(x)
                x = self.fc2(x)
                x = self.dropout(x)
                x = self.fc3(x)

                return x

        _ntm = Net()
        _ntm = _ntm.to(device=device)
        _ntm.load_state_dict(torch.load(self.ntm_adrs, map_location=device, weights_only=True))

        return _ntm.eval()



    

class PreprocessPredict:
    @staticmethod
    def tl_predictor(image, model, image_size=(64, 64)):
        classes = {0: "red", 1: "yellow", 2: "green", 3: "notDetected"}
        image = cv.resize(image, image_size)
        image = cv.cvtColor(image, cv.COLOR_BGR2HSV)
        image = (image.reshape(-1) / 255.0).reshape(1, -1)
        return classes[model.predict(image).item()] 

    @staticmethod
    def nt_predictor(image, model, device):
        classes = ["left", "right", "straight", "revolve"]
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = cv.resize(image, (200, 200)).astype("float32")
        image = (image / 255.0 - 0.5) / 0.5
        tensor = torch.as_tensor(image, device=device).permute(2, 0, 1).unsqueeze(0)

        with torch.inference_mode():
            prediction = torch.sigmoid(model(tensor))

        labels = (prediction >= 0.5).cpu().tolist()[0]
        found = " ".join(name for name, enabled in zip(classes, labels) if enabled)
        return found or "none"


model_container = ModelLoader(
    tlm_adrs=r"./traffic_light_phase/extra_trees_traffic_light.joblib",
    ntm_adrs=r"./no_turn_phase/nt_sign_best.pth",
    odm_adrs=r"./model_results/yolo26n_100Epoch/weights/best.onnx",
)
predictor = PreprocessPredict()
ODM = model_container.object_detection_model()
TLM, TLCLS, TLIMSZ = model_container.traffic_light_model()
NTM = model_container.no_turn_model()

NAMES = {
    0: "bus", 1: "car", 2: "crosswalk", 3: "motorcycle",
    4: "no turn", 5: "speed limit sign", 6: "stop sign",
    7: "traffic light", 8: "truck",
}

video_path = r"C:\Users\Administrator\Desktop\street data\videos\6.mp4"
cv.setNumThreads(min(4, os.cpu_count() or 1))
results = ODM(video_path, stream=True, conf=0.25, verbose=False, iou=0.6)

print("Start...")
start = time.perf_counter()
for result in results:
    frame = result.orig_img
    boxes = result.boxes
    if boxes is not None:
        classes = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy().astype(float)
        xyxys = boxes.xyxy.cpu().numpy().astype(int)

        for cls, conf, xyxy in zip(classes, confidences, xyxys):
            if conf <= 0.5:
                continue

            x1, y1, x2, y2 = xyxy
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            label = NAMES.get(int(cls), str(int(cls)))

            if cls == 7:
                label = f"traffic light: {predictor.tl_predictor(crop, TLM, TLIMSZ)}"
            elif cls == 4:
                label = f"no turn: {predictor.nt_predictor(crop, NTM, device)}"

            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv.putText(frame, label, (x1, max(y1 - 8, 18)), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv.imshow("Annotated Video", frame)
    if cv.waitKey(1) & 0xFF == ord("q"):
        break

cv.destroyAllWindows()
print("consumed time:", time.perf_counter() - start)









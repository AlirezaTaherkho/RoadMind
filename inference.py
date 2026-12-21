from ultralytics import YOLO
import joblib
import torch.nn as nn
import torch
import os
import cv2 as cv
import time
#------------------------------


class ModelLoader:
    def __init__(self, tlm_adrs, ntm_adrs, odm_adrs):
        self.tlm_adrs = tlm_adrs
        self.ntm_adrs = ntm_adrs
        self.odm_adrs = odm_adrs


    def object_detection_model(self):
        _odm = YOLO(self.odm_adrs, task="detect")

        return _odm


    def traffic_light_model(self):
        traffic_light_dict = joblib.load(self.tlm_adrs)
        _tlm = traffic_light_dict['model'] #Traffic Light Model
        _tlcls = traffic_light_dict['classes'] # Traffic Light Classes
        _tlimsz = traffic_light_dict['image_size'] #Traffic Light Image Size

        return _tlm, _tlcls, _tlimsz


    def no_turn_model(self):
        global device

        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"


        class Net(nn.Module):
            def __init__(self):
                super().__init__()

                self.conv1 = nn.Sequential(
                    nn.ZeroPad2d(1),
                    nn.Conv2d(3,32,3),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.MaxPool2d(2,2)
                )
                self.conv2 = nn.Sequential(
                    nn.ZeroPad2d(1),
                    nn.Conv2d(32,64,3),
                    nn.BatchNorm2d(64),
                    nn.LeakyReLU(),
                    nn.MaxPool2d(2,2)
                )
                self.conv3 = nn.Sequential(
                    nn.Conv2d(64,128,3),
                    nn.BatchNorm2d(128),
                    nn.LeakyReLU(),
                    nn.MaxPool2d(2,2)
                )
                self.dropout = nn.Dropout1d(0.2)

                self.fc1 = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(128*24*24, 128),
                    nn.ReLU()
                )
                self.fc2 = nn.Sequential(
                    nn.Linear(128, 64),
                    nn.ReLU()
                )
                self.fc3 = nn.Sequential(
                    nn.Linear(64, 4)
                )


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

        return _ntm
#--------------------------------------------------------------------------------------------------



class PreprocessPredict:
    @staticmethod
    def tl_predictor(image, model):
        CLASSES = {0: "red", 1: "yellow", 2: "green", 3: "notDetected"}

        image = cv.resize(image, (64,64))
        image = cv.cvtColor(image, cv.COLOR_BGR2HSV)
        image = image.reshape(-1)
        image = image / 255.0
        image = image.reshape(1, image.shape[0])
        prediction = model.predict(image).item()

        return CLASSES[prediction]


    @staticmethod
    def nt_predictor(image, model, device):
        CLASSES = ["left", "right", "straight", "revolve"]

        def class_select(output_list: list):
            founded_classes = ""
            for index, value in enumerate(output_list):
                if value:
                    founded_classes += CLASSES[index] + " "
            return founded_classes.strip() or "none"

        
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = cv.resize(image, (200, 200)).astype("float32")
        image = image / 255.0
        image = (image - 0.5) / 0.5
        image = torch.tensor(image).permute(2, 0, 1).unsqueeze(0)

        image = image.to(device= device)
        with torch.no_grad():
            output = model(image)

        prediction = torch.sigmoid(output)
        output_list = (prediction >= 0.5).cpu().tolist()[0]
        founded_classes = class_select(output_list)

        return founded_classes
#--------------------------------------------------------------------------------------------------


model_container = ModelLoader(tlm_adrs=r"./traffic_light_phase/extra_trees_traffic_light.joblib",
                              ntm_adrs=r"./no_turn_phase/nt_sign_best.pth",
                              odm_adrs=r"./model_results/yolo26n_100Epoch/weights/best_openvino_model")

predictor = PreprocessPredict()


ODM = model_container.object_detection_model()
TLM, TLCLS, TLIMSZ = model_container.traffic_light_model()
NTM = model_container.no_turn_model()

NAMES = {0: 'bus', 1: 'car', 2: 'crosswalk', 3: 'motorcycle',
        4: 'no turn', 5: 'speed limit sign', 6: 'stop sign', 7: 'traffic light', 8: 'truck'}



path = r"C:\Users\Administrator\Desktop\street data\videos"
video_files = os.listdir(path)



video_path = r"C:\Users\Administrator\Desktop\street data\videos\6.mp4"
results = ODM(video_path, stream=True, conf=0.25, verbose=False, iou=0.6)

traffic_light_show = False
no_turn_show = False

print("Start...")
start = time.perf_counter()
for result in results:
    frame = result.orig_img
    classes = result.boxes.cls.numpy().astype(int)
    confidences = result.boxes.conf.numpy().astype(float)
    xyxys = result.boxes.xyxy.numpy().astype(int)

    for cls, conf, xyxy in zip(classes, confidences, xyxys):
        if cls == 7:
            class_traffic = NAMES[cls]
            x1, y1, x2, y2 = xyxy
            if conf > 0.5:
                traffic_light = frame[y1:y2, x1:x2].copy()
                tl_pred = predictor.tl_predictor(image=traffic_light, model=TLM)

                traffic_light = cv.resize(traffic_light, (200,200))
                cv.putText(traffic_light, str(tl_pred), (5, 12), 1, cv.FONT_HERSHEY_PLAIN, (255,0,0), 1)

                traffic_light_show = True
        if cls == 4:
            class_turn = NAMES[cls]
            x1, y1, x2, y2 = xyxy
            if conf > 0.5:
                no_turn = frame[y1:y2, x1:x2].copy()
                nt_pred = predictor.nt_predictor(image=no_turn, model=NTM, device=device)

                no_turn = cv.resize(no_turn, (200,200))
                cv.putText(no_turn, str(nt_pred), (5, 12), 1, cv.FONT_HERSHEY_PLAIN, (255,0,0), 1)

                no_turn_show = True



    if traffic_light_show:
        cv.imshow(class_traffic, traffic_light)
    if no_turn_show:
        cv.imshow(class_turn, no_turn)


    cv.imshow("Annotated Video", frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cv.destroyAllWindows()
end = time.perf_counter()
print("consumed time: ", end - start)
















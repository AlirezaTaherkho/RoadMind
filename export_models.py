"""
Run ONCE (from the project folder, in your normal Python environment) to convert
the models that C++ cannot read directly into ONNX:

    pip install skl2onnx onnx
    python export_models.py
"""
import joblib
import torch
import torch.nn as nn
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from ultralytics import YOLO

TL_JOBLIB = r"./traffic_light_phase/extra_trees_traffic_light.joblib"
TL_ONNX = r"./traffic_light_phase/extra_trees_traffic_light.onnx"
NT_PTH = r"./no_turn_phase/nt_sign_best.pth"
NT_ONNX = r"./no_turn_phase/nt_sign_best.onnx"

# (path of the .pt file, imgsz) -> best.onnx is saved next to the .pt file.
# Use the same imgsz you used for the OpenVINO export.
YOLO_EXPORTS = [
    (r"./model_results/yolo26n_tuned/best.pt", 320),   # object detector (imgsz=320 in your code)
    (r"./speed_limit_phase/weights/best.pt", 128),     # speed-limit digit detector
]


# ---------------------------------------------------------------- traffic light
d = joblib.load(TL_JOBLIB)
model, image_size = d["model"], d["image_size"]

onx = convert_sklearn(
    model,
    initial_types=[("input", FloatTensorType([None, int(model.n_features_in_)]))],
    options={id(model): {"zipmap": False}},       # plain tensors instead of dicts
    target_opset={"": 17, "ai.onnx.ml": 3},
)
meta = onx.metadata_props.add()                    # C++ reads the image size from here
meta.key, meta.value = "image_size", f"{image_size[0]},{image_size[1]}"
with open(TL_ONNX, "wb") as f:
    f.write(onx.SerializeToString())
print("saved", TL_ONNX)


# -------------------------------------------------------------------- no turn
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(nn.ZeroPad2d(1), nn.Conv2d(3, 32, 3), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv2 = nn.Sequential(nn.ZeroPad2d(1), nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.LeakyReLU(), nn.MaxPool2d(2, 2))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 128, 3), nn.BatchNorm2d(128), nn.LeakyReLU(), nn.MaxPool2d(2, 2))
        self.dropout = nn.Dropout1d(0.2)
        self.fc1 = nn.Sequential(nn.Flatten(), nn.Linear(128 * 24 * 24, 128), nn.ReLU())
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


net = Net()
net.load_state_dict(torch.load(NT_PTH, map_location="cpu", weights_only=True))
net.eval()  # inference mode (BatchNorm running stats, no dropout)

torch.onnx.export(
    net,
    torch.zeros(1, 3, 200, 200),
    NT_ONNX,
    input_names=["input"],
    output_names=["logits"],
    opset_version=17,
    dynamo=False,  # classic exporter, no extra packages needed (torch >= 2.5)
)
print("saved", NT_ONNX)


# ------------------------------------------------------- YOLO models (OpenVINO -> ONNX)
for pt_path, imgsz in YOLO_EXPORTS:
    out = YOLO(pt_path).export(format="onnx", imgsz=imgsz)
    print("saved", out)

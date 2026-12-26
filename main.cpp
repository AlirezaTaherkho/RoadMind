// main.cpp  -  C++ port of the Python street-video pipeline
//   YOLO (ONNX)  ->  traffic-light classifier (ExtraTrees, ONNX)
//                ->  no-turn multi-label classifier (CNN, ONNX)
//                ->  speed-limit digit detector (YOLO, ONNX)
//
// Build: see CMakeLists.txt     Run: street_detector.exe [video_path] [--cuda]

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Small wrapper around an ONNX Runtime session
// ---------------------------------------------------------------------------
class OnnxModel {
public:
    OnnxModel(Ort::Env& env, const std::string& path, bool use_cuda) {
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (use_cuda) {
            try {
                OrtCUDAProviderOptions cuda_options{};
                options.AppendExecutionProvider_CUDA(cuda_options);
            } catch (const Ort::Exception& e) {
                std::cerr << "CUDA is not available, falling back to CPU: " << e.what() << "\n";
            }
        }
        // path.c_str() is wchar_t* on Windows and char* on Linux, same as ORTCHAR_T
        session_ = std::make_unique<Ort::Session>(env, std::filesystem::path(path).c_str(), options);

        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < session_->GetInputCount(); ++i)
            input_names_.emplace_back(session_->GetInputNameAllocated(i, allocator).get());
        for (size_t i = 0; i < session_->GetOutputCount(); ++i)
            output_names_.emplace_back(session_->GetOutputNameAllocated(i, allocator).get());
    }

    std::vector<int64_t> input_shape() const {
        return session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    }

    std::string metadata(const std::string& key) const {
        Ort::AllocatorWithDefaultOptions allocator;
        auto meta = session_->GetModelMetadata();
        auto value = meta.LookupCustomMetadataMapAllocated(key.c_str(), allocator);
        return value ? std::string(value.get()) : std::string();
    }

    std::vector<Ort::Value> run(Ort::Value& input) {
        std::vector<const char*> in_names, out_names;
        for (const auto& n : input_names_) in_names.push_back(n.c_str());
        for (const auto& n : output_names_) out_names.push_back(n.c_str());
        return session_->Run(Ort::RunOptions{nullptr}, in_names.data(), &input, 1,
                             out_names.data(), out_names.size());
    }

private:
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_, output_names_;
};

static Ort::Value make_tensor(float* data, size_t count, const std::vector<int64_t>& shape) {
    static Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<float>(mem, data, count, shape.data(), shape.size());
}

// ---------------------------------------------------------------------------
// ModelLoader
// ---------------------------------------------------------------------------
struct TrafficLightModel {
    std::unique_ptr<OnnxModel> model;
    cv::Size image_size;
};

class ModelLoader {
public:
    ModelLoader(Ort::Env& env, std::string tlm_adrs, std::string ntm_adrs, std::string odm_adrs,
                std::string slm_adrs, bool use_cuda)
        : env_(env), tlm_adrs_(std::move(tlm_adrs)), ntm_adrs_(std::move(ntm_adrs)),
          odm_adrs_(std::move(odm_adrs)), slm_adrs_(std::move(slm_adrs)), use_cuda_(use_cuda) {}

    std::unique_ptr<OnnxModel> object_detection_model() {
        return std::make_unique<OnnxModel>(env_, odm_adrs_, use_cuda_);
    }

    TrafficLightModel traffic_light_model() {
        TrafficLightModel tl;
        // the tree model runs on CPU anyway
        tl.model = std::make_unique<OnnxModel>(env_, tlm_adrs_, false);
        tl.image_size = cv::Size(64, 64);  // default, overwritten by the model metadata
        std::istringstream iss(tl.model->metadata("image_size"));  // "w,h"
        int w = 0, h = 0;
        char comma = 0;
        if (iss >> w >> comma >> h && comma == ',' && w > 0 && h > 0) tl.image_size = cv::Size(w, h);
        return tl;
    }

    std::unique_ptr<OnnxModel> speed_limit_model() {
        return std::make_unique<OnnxModel>(env_, slm_adrs_, use_cuda_);
    }

    std::unique_ptr<OnnxModel> no_turn_model() {
        return std::make_unique<OnnxModel>(env_, ntm_adrs_, use_cuda_);
    }

private:
    Ort::Env& env_;
    std::string tlm_adrs_, ntm_adrs_, odm_adrs_, slm_adrs_;
    bool use_cuda_;
};

// ---------------------------------------------------------------------------
// YOLO detector (letterbox + postprocess, replaces ultralytics)
// ---------------------------------------------------------------------------
struct Detection {
    int x1, y1, x2, y2;
    float conf;
    int cls;
};

// Greedy per-class NMS (own implementation, no dependency on cv::dnn::NMSBoxes*).
// Returns the indices of the kept boxes, sorted by score (high -> low).
static std::vector<int> nms_per_class(const std::vector<cv::Rect2f>& boxes,
                                      const std::vector<float>& scores,
                                      const std::vector<int>& ids, float iou_thr) {
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<char> removed(boxes.size(), 0);
    std::vector<int> keep;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const int i = order[oi];
        if (removed[i]) continue;
        keep.push_back(i);
        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            const int j = order[oj];
            if (removed[j] || ids[j] != ids[i]) continue;
            const float inter = (boxes[i] & boxes[j]).area();
            const float uni = boxes[i].area() + boxes[j].area() - inter;
            if (uni > 0.f && inter / uni > iou_thr) removed[j] = 1;
        }
    }
    return keep;
}

class YoloDetector {
public:
    // default_imgsz is only used if the ONNX model has a dynamic input size
    explicit YoloDetector(OnnxModel& model, int64_t default_imgsz = 640) : model_(model) {
        auto s = model_.input_shape();  // [1,3,H,W]
        in_h_ = (s.size() == 4 && s[2] > 0) ? s[2] : default_imgsz;
        in_w_ = (s.size() == 4 && s[3] > 0) ? s[3] : default_imgsz;
    }

    // Returned detections are sorted by confidence (high -> low), like ultralytics.
    std::vector<Detection> detect(const cv::Mat& frame, float conf_thr, float iou_thr) {
        // ---- letterbox (same as ultralytics: keep ratio, centered, gray 114 padding)
        const float r = std::min(static_cast<float>(in_h_) / frame.rows,
                                 static_cast<float>(in_w_) / frame.cols);
        const int new_w = static_cast<int>(std::round(frame.cols * r));
        const int new_h = static_cast<int>(std::round(frame.rows * r));
        const float dw = (in_w_ - new_w) / 2.0f, dh = (in_h_ - new_h) / 2.0f;
        const int left = static_cast<int>(std::round(dw - 0.1f));
        const int right = static_cast<int>(std::round(dw + 0.1f));
        const int top = static_cast<int>(std::round(dh - 0.1f));
        const int bottom = static_cast<int>(std::round(dh + 0.1f));

        cv::Mat resized, padded;
        cv::resize(frame, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
        cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT,
                           cv::Scalar(114, 114, 114));
        if (padded.cols != in_w_ || padded.rows != in_h_)
            cv::resize(padded, padded, cv::Size(static_cast<int>(in_w_), static_cast<int>(in_h_)));

        // BGR -> RGB, /255, HWC -> NCHW
        cv::Mat blob = cv::dnn::blobFromImage(padded, 1.0 / 255.0, cv::Size(), cv::Scalar(), true,
                                              false, CV_32F);

        std::vector<int64_t> shape{1, 3, in_h_, in_w_};
        Ort::Value input = make_tensor(blob.ptr<float>(), blob.total(), shape);
        auto outputs = model_.run(input);

        const float* out = outputs[0].GetTensorData<float>();
        const auto oshape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();

        std::vector<Detection> dets;
        auto add = [&](float x1, float y1, float x2, float y2, float conf, int cls) {
            Detection d;
            d.x1 = static_cast<int>((x1 - left) / r);
            d.y1 = static_cast<int>((y1 - top) / r);
            d.x2 = static_cast<int>((x2 - left) / r);
            d.y2 = static_cast<int>((y2 - top) / r);
            d.conf = conf;
            d.cls = cls;
            dets.push_back(d);
        };

        if (oshape.size() == 3 && oshape[2] == 6) {
            // End-to-end (NMS-free) export: [1, 300, 6] = x1,y1,x2,y2,conf,cls
            for (int64_t i = 0; i < oshape[1]; ++i) {
                const float* p = out + i * 6;
                if (p[4] < conf_thr) continue;
                add(p[0], p[1], p[2], p[3], p[4], static_cast<int>(p[5]));
            }
        } else if (oshape.size() == 3 && oshape[1] < oshape[2]) {
            // Classic export: [1, 4+nc, N] = cx,cy,w,h,class scores...  (needs NMS)
            const int64_t C = oshape[1], N = oshape[2];
            const int nc = static_cast<int>(C - 4);
            std::vector<cv::Rect2f> boxes;
            std::vector<float> scores;
            std::vector<int> ids;
            for (int64_t i = 0; i < N; ++i) {
                int best = 0;
                float best_s = out[4 * N + i];
                for (int c = 1; c < nc; ++c) {
                    float s = out[(4 + c) * N + i];
                    if (s > best_s) { best_s = s; best = c; }
                }
                if (best_s < conf_thr) continue;
                float cx = out[i], cy = out[N + i], w = out[2 * N + i], h = out[3 * N + i];
                boxes.emplace_back(cx - w / 2, cy - h / 2, w, h);
                scores.push_back(best_s);
                ids.push_back(best);
            }
            const std::vector<int> keep = nms_per_class(boxes, scores, ids, iou_thr);
            for (int k : keep) {
                const cv::Rect2f& b = boxes[k];
                add(b.x, b.y, b.x + b.width, b.y + b.height, scores[k], ids[k]);
            }
        } else {
            throw std::runtime_error("Unexpected YOLO output shape");
        }

        std::stable_sort(dets.begin(), dets.end(),
                         [](const Detection& a, const Detection& b) { return a.conf > b.conf; });
        return dets;
    }

private:
    OnnxModel& model_;
    int64_t in_h_, in_w_;
};

// ---------------------------------------------------------------------------
// PreprocessPredict
// ---------------------------------------------------------------------------
class PreprocessPredict {
public:
    static std::string tl_predictor(const cv::Mat& image, OnnxModel& model, cv::Size image_size) {
        static const std::array<const char*, 4> classes{"red", "yellow", "green", "notDetected"};

        cv::Mat resized, hsv, f;
        cv::resize(image, resized, image_size);
        cv::cvtColor(resized, hsv, cv::COLOR_BGR2HSV);
        hsv.convertTo(f, CV_32F, 1.0 / 255.0);  // continuous HWC buffer == reshape(-1)

        const int64_t n = static_cast<int64_t>(f.total() * f.channels());
        Ort::Value input = make_tensor(f.ptr<float>(), static_cast<size_t>(n), {1, n});
        auto outputs = model.run(input);

        const int64_t label = outputs[0].GetTensorData<int64_t>()[0];
        if (label < 0 || label >= static_cast<int64_t>(classes.size())) return "notDetected";
        return classes[static_cast<size_t>(label)];
    }

    static std::string nt_predictor(const cv::Mat& image, OnnxModel& model) {
        static const std::array<const char*, 4> classes{"left", "right", "straight", "revolve"};
        constexpr int S = 200;

        cv::Mat rgb, resized, f;
        cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
        cv::resize(rgb, resized, cv::Size(S, S));
        resized.convertTo(f, CV_32F, 1.0 / 127.5, -1.0);  // (x/255 - 0.5) / 0.5

        // HWC -> CHW
        std::vector<float> chw(3 * S * S);
        std::vector<cv::Mat> planes;
        for (int c = 0; c < 3; ++c) planes.emplace_back(S, S, CV_32F, chw.data() + c * S * S);
        cv::split(f, planes);

        Ort::Value input = make_tensor(chw.data(), chw.size(), {1, 3, S, S});
        auto outputs = model.run(input);
        const float* logits = outputs[0].GetTensorData<float>();

        std::string found;
        for (size_t i = 0; i < classes.size(); ++i) {
            const float p = 1.0f / (1.0f + std::exp(-logits[i]));  // sigmoid
            if (p >= 0.5f) {
                if (!found.empty()) found += " ";
                found += classes[i];
            }
        }
        return found.empty() ? "none" : found;
    }

    static std::string sl_predictor(const cv::Mat& image, YoloDetector& model, int image_size = 128) {
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(image_size, image_size));
        // ultralytics predict() defaults: iou = 0.7
        const auto dets = model.detect(resized, 0.25f, 0.7f);

        // num = num[::-1]  ->  join the class ids in reversed (confidence) order
        std::string sign;
        for (auto it = dets.rbegin(); it != dets.rend(); ++it) sign += std::to_string(it->cls);
        return sign;
    }
};

// ---------------------------------------------------------------------------
// One distinct color (BGR) per class, used for both the box and its label.
static cv::Scalar color_for(int cls) {
    static const std::array<cv::Scalar, 9> palette{{
        cv::Scalar(0, 165, 255),    // 0 bus: orange
        cv::Scalar(0, 255, 0),      // 1 car: green
        cv::Scalar(255, 255, 0),    // 2 crosswalk: cyan
        cv::Scalar(255, 0, 255),    // 3 motorcycle: magenta
        cv::Scalar(0, 0, 255),      // 4 no turn: red
        cv::Scalar(0, 255, 255),    // 5 speed limit sign: yellow
        cv::Scalar(255, 128, 0),    // 6 stop sign: azure blue
        cv::Scalar(203, 192, 255),  // 7 traffic light: pink
        cv::Scalar(255, 255, 255),  // 8 truck: white
    }};
    if (cls >= 0 && cls < static_cast<int>(palette.size())) return palette[static_cast<size_t>(cls)];
    return cv::Scalar(200, 200, 200);  // unknown class: gray
}

int main(int argc, char** argv) {
    std::string video_path = R"(C:\Users\Administrator\Desktop\street data\videos\6.mp4)";
    bool use_cuda = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cuda") use_cuda = true;
        else video_path = a;
    }

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "street_detector");
        ModelLoader model_container(
            env,
            R"(./traffic_light_phase/extra_trees_traffic_light.onnx)",
            R"(./no_turn_phase/nt_sign_best.onnx)",
            R"(./model_results/yolo26n_tuned/best.onnx)",
            R"(./speed_limit_phase/weights/best.onnx)",
            use_cuda);

        auto ODM = model_container.object_detection_model();
        auto TL = model_container.traffic_light_model();
        auto NTM = model_container.no_turn_model();
        auto SLM = model_container.speed_limit_model();
        YoloDetector detector(*ODM, 320);   // imgsz=320
        YoloDetector sl_detector(*SLM);

        const std::map<int, std::string> NAMES = {
            {0, "bus"},       {1, "car"},           {2, "crosswalk"},
            {3, "motorcycle"}, {4, "no turn"},      {5, "speed limit sign"},
            {6, "stop sign"}, {7, "traffic light"}, {8, "truck"}};

        unsigned threads = std::thread::hardware_concurrency();
        if (threads == 0) threads = 1;
        cv::setNumThreads(static_cast<int>(std::min(4u, threads)));

        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            std::cerr << "Cannot open video: " << video_path << "\n";
            return 1;
        }

        std::cout << "Start...\n";
        const auto start = std::chrono::steady_clock::now();

        int jump = 0;
        cv::Mat frame;
        while (cap.read(frame)) {
            const auto dets = detector.detect(frame, 0.25f, 0.6f);

            if (jump) {
                --jump;
                continue;
            }

            for (const auto& d : dets) {
                if (d.conf <= 0.5f) continue;

                const int x1 = std::max(0, d.x1), y1 = std::max(0, d.y1);
                const int x2 = std::min(frame.cols, d.x2), y2 = std::min(frame.rows, d.y2);
                if (x2 <= x1 || y2 <= y1) continue;

                cv::Mat crop = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
                auto it = NAMES.find(d.cls);
                std::string label = (it != NAMES.end()) ? it->second : std::to_string(d.cls);

                if (d.cls == 7) {
                    label = "traffic light: " +
                            PreprocessPredict::tl_predictor(crop, *TL.model, TL.image_size);
                    jump += 1;
                }
                
                if (d.cls == 4) {
                    label = "no turn: " + PreprocessPredict::nt_predictor(crop, *NTM);
                    jump += 1;
                }

                if (d.cls == 5) {
                    label = PreprocessPredict::sl_predictor(crop, sl_detector);
                    jump += 1;
                }

                const cv::Scalar color = color_for(d.cls);
                cv::rectangle(frame, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
                cv::putText(frame, label, cv::Point(x1, std::max(y1 - 8, 18)),
                            cv::FONT_HERSHEY_SIMPLEX, 1, color, 2);
            }

            cv::imshow("Annotated Video", frame);
            if ((cv::waitKey(1) & 0xFF) == 'q') break;
        }

        cv::destroyAllWindows();
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "consumed time: " << elapsed.count() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

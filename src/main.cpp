#include <yaml-cpp/yaml.h>
#include <iostream>
#include <print>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <onnxruntime_cxx_api.h>
#include <text_recognition/pp_ocrv6.hpp>

int main2() {
    auto img = cv::imread("word.png");
    auto model = PPOCRv6TextRecognition("pp_ocrv6_rec.onnx");
}



int main() {
    auto img = cv::imread("word.png");
    auto model = PPOCRv6TextRecognition(PPOCRv6Variant::SMALL);

    auto res = model.predict(img);
    std::println("text: {} | conf: {}", res.text, res.score);
}

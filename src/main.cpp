#include <yaml-cpp/yaml.h>
#include <iostream>
#include <print>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <onnxruntime_cxx_api.h>
#include <text_recognition/pp_ocrv6.hpp>

int main() {
    auto img = cv::imread("word.png");
    ppcpp::ModelConfig config = {};
    auto model = ppcpp::PPOCRv6TextRecognition(
        ppcpp::PPOCRv6Variant::MEDIUM
    );

    auto results = model.predict({img, img, img, img, img});

    return 0;
}

#pragma once

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>


namespace utils {

inline Ort::Value make_tensor(const cv::Mat& mat) {
    if (mat.empty())
        throw std::runtime_error("Input Mat is empty");

    if (mat.type() != CV_32F)
        throw std::runtime_error("Input Mat must be CV_32F");

    if (!mat.isContinuous())
        throw std::runtime_error("Input Mat must be continuous");

    std::vector<int64_t> shape;

    if (mat.dims == 2) {
        shape = {1, mat.rows, mat.cols};
    } else if (mat.dims == 3) {
        shape = {
            1,
            mat.size[0],
            mat.size[1],
            mat.size[2]
        };
    } else if (mat.dims == 4) {
        shape = {
            mat.size[0],
            mat.size[1],
            mat.size[2],
            mat.size[3]
        };
    } else {
        throw std::runtime_error("Unsupported Mat dimensions");
    }

    auto memory_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator,
        OrtMemTypeDefault
    );

    return Ort::Value::CreateTensor<float>(
        memory_info,
        const_cast<float*>(mat.ptr<float>()),
        mat.total(),
        shape.data(),
        shape.size()
    );
}

} // namespace utils

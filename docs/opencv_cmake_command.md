Since opencv (cv2) is only being used with a limited
set of features, it is recommended to build opencv with
the following configuration

```shell
OPENCV_INSTALLATION_PATH=/home/nova/src/programming/ppcpp/thirdparty/opencv

cmake -S . -B build \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_INSTALL_PREFIX="${OPENCV_INSTALLATION_PATH}" \
  -D BUILD_LIST=core,imgproc,imgcodecs,geometry \
  -D BUILD_SHARED_LIBS=OFF \
  -D BUILD_opencv_world=OFF \
  -D BUILD_opencv_apps=OFF \
  -D BUILD_TESTS=OFF \
  -D BUILD_PERF_TESTS=OFF \
  -D BUILD_EXAMPLES=OFF \
  -D BUILD_DOCS=OFF \
  -D BUILD_opencv_python2=OFF \
  -D BUILD_opencv_python3=OFF \
  -D BUILD_opencv_python_tests=OFF \
  -D OPENCV_ENABLE_NONFREE=OFF \
  -D WITH_CUDA=OFF \
  -D WITH_FFMPEG=OFF \
  -D WITH_GSTREAMER=OFF \
  -D WITH_GTK=OFF \
  -D WITH_QT=OFF \
  -D WITH_TBB=OFF \
  -D WITH_OPENMP=OFF \
  -D WITH_IPP=OFF \
  -D WITH_EIGEN=OFF \
  -D WITH_LAPACK=OFF \
  -D WITH_VTK=OFF \
  -D WITH_OPENCL=OFF \
  -D WITH_CLDNN=OFF \
  -D WITH_DNN=OFF \
  -D WITH_MSMF=OFF \
  -D WITH_V4L=OFF \
  -D WITH_LIBV4L=OFF \
  -D WITH_PROTOBUF=OFF \
  -D WITH_GPHOTO2=OFF \
  -D WITH_1394=OFF \
  -D WITH_ITT=OFF \
  -D WITH_OBSENSOR=OFF \
  -D WITH_AVIF=OFF \
  -D WITH_JPEGXL=OFF \
  -D WITH_IMGCODEC_HDR=OFF \
  -D WITH_IMGCODEC_PFM=OFF \
  -D WITH_IMGCODEC_PXM=OFF \
  -D WITH_IMGCODEC_SUNRASTER=OFF \
  -D WITH_IMGCODEC_GIF=OFF \
  -D WITH_OPENEXR=OFF \
  -D WITH_JASPER=OFF \
  -D WITH_OPENJPEG=OFF
```

Build and install opencv

```shell
cmake --build build -j$(nproc)
cmake --install build
```

Integrate with cmake

```cmake
set(OpenCV_DIR "${OPENCV_INSTALLATION_PATH}")
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs geometry)
target_link_libraries(myapp PRIVATE OpenCV::core OpenCV::imgproc
  OpenCV::imgcodecs OpenCV::geometry)
```

Note: OpenCV 5 moved `minAreaRect`, `contourArea`, `arcLength` and
`getPerspectiveTransform` into the `geometry` module, so text detection and
the demo require it in addition to `core`, `imgproc`, and `imgcodecs`.

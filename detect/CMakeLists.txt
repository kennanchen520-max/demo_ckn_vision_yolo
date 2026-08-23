cmake_minimum_required(VERSION 3.10)
  project(rm_detect)

  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)

  find_package(OpenCV REQUIRED)
  include_directories(${OpenCV_INCLUDE_DIRS})

  set(ONNXRUNTIME_DIR ${CMAKE_SOURCE_DIR}/onnxruntime-linux-x64-1.29.0)
  include_directories(${ONNXRUNTIME_DIR}/include)
  set(CMAKE_BUILD_RPATH ${ONNXRUNTIME_DIR}/lib)

  add_executable(detect src/detect.cpp)
  target_link_libraries(detect ${ONNXRUNTIME_DIR}/lib/libonnxruntime.so ${OpenCV_LIBS})

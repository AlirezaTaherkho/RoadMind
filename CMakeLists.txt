cmake_minimum_required(VERSION 3.16)
project(street_detector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Pass these when configuring:
#   -DOpenCV_DIR=C:/opencv/build
#   -DONNXRUNTIME_DIR=C:/onnxruntime-win-x64-<version>
find_package(OpenCV REQUIRED)
set(ONNXRUNTIME_DIR "" CACHE PATH "Folder of the extracted ONNX Runtime package")

add_executable(street_detector main.cpp)
target_include_directories(street_detector PRIVATE ${ONNXRUNTIME_DIR}/include)
target_link_directories(street_detector PRIVATE ${ONNXRUNTIME_DIR}/lib)
target_link_libraries(street_detector PRIVATE ${OpenCV_LIBS} onnxruntime)

# Copy the onnxruntime DLLs next to the exe (Windows ships an old onnxruntime.dll
# in System32; the local copy must win).
if(WIN32)
  file(GLOB ORT_DLLS "${ONNXRUNTIME_DIR}/lib/*.dll")
  add_custom_command(TARGET street_detector POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ORT_DLLS} $<TARGET_FILE_DIR:street_detector>)
endif()

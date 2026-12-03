cmake_minimum_required(VERSION 3.10)
project(VisionInspectionWizard LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Qt5 5.12 REQUIRED COMPONENTS Widgets)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d)
add_executable(VisionInspectionWizard main.cpp flow_graph.h backend/additional_algorithms/contour_existence.h backend/additional_algorithms/scratch_detection.h backend/relationships/contour_relationships.h backend/sv_preprocessing.cpp backend/roi_geometry.cpp backend/fixture/FixtureLocator.cpp backend/fixture/sv_fixture.cpp backend/fixture/roi_alignment.cpp backend/fixture/RectifiedPatch.cpp backend/ocr/sv_ocr_tool.cpp backend/code/sv_code_detection_tool.cpp backend/dl/sv_deep_learning_tool.cpp backend/sv_line_detection.cpp backend/circle_pa.cpp
    backend/measurements/measurement_registry.cpp
    backend/measurements/line_length.cpp
    backend/measurements/line_angle.cpp
    backend/measurements/line_straightness.cpp
    backend/measurements/line_undulation.cpp
    backend/measurements/line_max_deviation.cpp
    backend/measurements/line_average_deviation.cpp
    backend/measurements/line_rms_deviation.cpp
    backend/measurements/line_roughness.cpp
    backend/measurements/line_start_x.cpp
    backend/measurements/line_start_y.cpp
    backend/measurements/line_end_x.cpp
    backend/measurements/line_end_y.cpp
    backend/measurements/line_rate.cpp
    backend/measurements/circle_radius.cpp
    backend/measurements/circle_diameter.cpp
    backend/measurements/circle_center_x.cpp
    backend/measurements/circle_center_y.cpp
    backend/measurements/circle_min_diameter.cpp
    backend/measurements/circle_max_diameter.cpp
    backend/measurements/circle_ovality.cpp
    backend/measurements/circle_roundness.cpp
    backend/measurements/circle_radial_rms.cpp
    backend/measurements/circle_max_deviation.cpp
    backend/measurements/circle_waviness.cpp
    backend/measurements/circle_roughness.cpp
    backend/measurements/circle_rate.cpp
    backend/additional_algorithms/algorithm_common.cpp
    backend/additional_algorithms/edge_count.cpp
    backend/additional_algorithms/spot_existence.cpp
    backend/additional_algorithms/sv_gray_area.cpp
    backend/additional_algorithms/sv_template_match.cpp
    backend/additional_algorithms/sv_contour_match.cpp
    backend/additional_algorithms/sv_vizbot_color_count.cpp
    backend/additional_algorithms/sv_vizbot_color_contrast.cpp
    backend/additional_algorithms/sv_vizbot_color_recognition.cpp
    backend/additional_algorithms/sv_vizbot_color_measurement.cpp
    backend/additional_algorithms/sv_vizbot_color_patch_count.cpp
    backend/relationships/relationship_registry.cpp
    backend/relationships/circle_circle_annular_thickness.cpp
    backend/relationships/circle_circle_area_difference.cpp
    backend/relationships/circle_circle_center_distance.cpp
    backend/relationships/circle_circle_center_offset_x.cpp
    backend/relationships/circle_circle_center_offset_y.cpp
    backend/relationships/circle_circle_concentricity_2d.cpp
    backend/relationships/circle_circle_diameter_difference.cpp
    backend/relationships/circle_circle_internal_clearance.cpp
    backend/relationships/circle_circle_min_distance.cpp
    backend/relationships/circle_circle_overlap_depth.cpp
    backend/relationships/circle_circle_radius_difference.cpp
    backend/relationships/circle_circle_radius_ratio.cpp
    backend/relationships/circle_circle_signed_clearance.cpp
    backend/relationships/line_circle_center_distance.cpp
    backend/relationships/line_circle_intersections.cpp
    backend/relationships/line_circle_midpoint_distance.cpp
    backend/relationships/line_circle_min_distance.cpp
    backend/relationships/line_circle_tangency_error.cpp
    backend/relationships/line_line_angle.cpp
    backend/relationships/line_line_intersection.cpp
    backend/relationships/line_line_max_endpoint_distance.cpp
    backend/relationships/line_line_midpoint_distance.cpp
    backend/relationships/line_line_min_distance.cpp
    backend/relationships/line_line_parallelism.cpp
    backend/relationships/line_line_perpendicularity.cpp
    backend/relationships/line_line_signed_offset.cpp)
target_include_directories(VisionInspectionWizard PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(VisionInspectionWizard PRIVATE Qt5::Widgets ${OpenCV_LIBS})

# Self-contained build: ONNX Runtime and the OCR models ship in this folder
# (third_party/onnxruntime-1.18.1, models/ocr). The project path goes into a
# generated header so the app finds models/ocr wherever the folder was copied.
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/backend/project_paths.h
     "#pragma once\n#define VIW_PROJECT_DIR \"${CMAKE_CURRENT_SOURCE_DIR}\"\n")
target_include_directories(VisionInspectionWizard PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/backend)

# OCR Tool (vizbot ocr_tool): the engine in backend/ocr needs ONNX Runtime
# (bundled by default, or -DORT_ROOT=<install>); OpenVINO adds the faster engine.
# Without ONNX Runtime the OCR Tool builds and reports its engine is not available.
set(ORT_ROOT "" CACHE PATH "ONNX Runtime install root (empty = the bundled copy)")
set(OPENVINO_ROOT "/opt/intel/openvino_2026.0.0" CACHE PATH "OpenVINO install root")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(VIW_ARCH aarch64)
else()
    set(VIW_ARCH x86_64)
endif()
set(BUNDLED_ORT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-1.18.1)
if(ORT_ROOT STREQUAL "" AND EXISTS ${BUNDLED_ORT}/lib/${VIW_ARCH}/libonnxruntime.so.1.18.1)
    set(ORT_INCLUDE_DIR ${BUNDLED_ORT}/include)
    set(ORT_LIBRARY ${BUNDLED_ORT}/lib/${VIW_ARCH}/libonnxruntime.so.1.18.1)
else()
    if(ORT_ROOT STREQUAL "")
        set(ORT_ROOT /usr/local)
    endif()
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS "${ORT_ROOT}/include")
    find_library(ORT_LIBRARY onnxruntime HINTS "${ORT_ROOT}/lib")
endif()
if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
    message(STATUS "OCR Tool: ONNX Runtime ${ORT_LIBRARY}")
    get_filename_component(ORT_LIBDIR ${ORT_LIBRARY} DIRECTORY)
    file(GLOB VIW_OCR_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/backend/ocr/*.cpp)
    list(FILTER VIW_OCR_SOURCES EXCLUDE REGEX "(sv_ocr_tool|OpenvinoOcrEngine)\\.cpp$")
    target_sources(VisionInspectionWizard PRIVATE ${VIW_OCR_SOURCES})
    target_compile_definitions(VisionInspectionWizard PRIVATE VIW_HAVE_OCR)
    target_include_directories(VisionInspectionWizard PRIVATE ${ORT_INCLUDE_DIR})
    target_link_libraries(VisionInspectionWizard PRIVATE ${ORT_LIBRARY})
    set(VIW_RPATH ${ORT_LIBDIR})
    if(VIW_ARCH STREQUAL aarch64)
        set(OPENVINO_LIBDIR "${OPENVINO_ROOT}/runtime/lib/aarch64")
    else()
        set(OPENVINO_LIBDIR "${OPENVINO_ROOT}/runtime/lib/intel64")
    endif()
    if(EXISTS "${OPENVINO_LIBDIR}/libopenvino.so" AND EXISTS "${OPENVINO_ROOT}/runtime/include/openvino/openvino.hpp")
        message(STATUS "OCR Tool: OpenVINO ${OPENVINO_ROOT}")
        target_sources(VisionInspectionWizard PRIVATE backend/ocr/OpenvinoOcrEngine.cpp)
        target_compile_definitions(VisionInspectionWizard PRIVATE VIZBOT_WITH_OPENVINO)
        target_include_directories(VisionInspectionWizard PRIVATE "${OPENVINO_ROOT}/runtime/include")
        target_link_libraries(VisionInspectionWizard PRIVATE "${OPENVINO_LIBDIR}/libopenvino.so")
        list(APPEND VIW_RPATH ${OPENVINO_LIBDIR})
    else()
        message(STATUS "OCR Tool: OpenVINO not found - the OCR Tool uses the paddle_ort engine")
    endif()
    set_target_properties(VisionInspectionWizard PROPERTIES BUILD_RPATH "${VIW_RPATH}")
else()
    message(STATUS "OCR Tool: ONNX Runtime not found - the OCR Tool will report that its engine is not available")
endif()

# Deep Learning (vizbot segmentation, dl_classify, dl_anomaly): the plugins in
# backend/dl run ONNX models on ONNX Runtime (the OCR Tool's copy), OpenCV dnn,
# and OpenVINO when the OCR block above found it. nlohmann/json ships in
# third_party. Without ONNX Runtime or OpenCV dnn the three features build and
# report that their engine is not available.
if(ORT_INCLUDE_DIR AND ORT_LIBRARY AND TARGET opencv_dnn)
    message(STATUS "Deep Learning: ONNX Runtime + OpenCV dnn")
    target_sources(VisionInspectionWizard PRIVATE
        backend/dl/BackendRace.cpp backend/dl/ModelClasses.cpp backend/dl/OnnxShape.cpp
        backend/dl/OpenvinoEngine.cpp backend/dl/OrtDevice.cpp
        backend/dl/dl_nvidia_segmentation.cpp backend/dl/dl_nvidia_classify.cpp
        backend/dl/dl_nvidia_anomaly.cpp)
    target_compile_definitions(VisionInspectionWizard PRIVATE VIW_HAVE_DL)
    target_include_directories(VisionInspectionWizard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann-json-3.11.3/include)
    find_package(Threads REQUIRED)
    target_link_libraries(VisionInspectionWizard PRIVATE opencv_dnn Threads::Threads)
else()
    message(STATUS "Deep Learning: ONNX Runtime or OpenCV dnn not found - the three features will report that their engine is not available")
endif()

# Code Detection (vizbot code_detection): zbar (1D, QR, PDF417) + libdmtx
# (DataMatrix) - apt: libzbar-dev libdmtx-dev; ZXing-C++ 2.x (libzxing-dev)
# adds Aztec Code and MaxiCode. Without zbar + libdmtx the tool builds and
# reports its engine is not available.
find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
    pkg_check_modules(ZBAR IMPORTED_TARGET zbar)
    pkg_check_modules(DMTX IMPORTED_TARGET libdmtx)
    pkg_check_modules(ZXING IMPORTED_TARGET zxing>=2.0)
endif()
if(ZBAR_FOUND AND DMTX_FOUND AND TARGET opencv_objdetect)
    message(STATUS "Code Detection: zbar ${ZBAR_VERSION} + libdmtx ${DMTX_VERSION}")
    find_package(Threads REQUIRED)
    target_sources(VisionInspectionWizard PRIVATE
        backend/code/BarcodeDetector.cpp backend/code/CodeDetectionTool.cpp
        backend/code/CodeEngineFactory.cpp backend/code/CodeFilter.cpp
        backend/code/CodeRegionProposer.cpp backend/code/DataMatrixDetector.cpp
        backend/code/SourceFrame.cpp backend/code/ZbarDmtxCodeEngine.cpp)
    target_compile_definitions(VisionInspectionWizard PRIVATE VIW_HAVE_CODE)
    target_link_libraries(VisionInspectionWizard PRIVATE PkgConfig::ZBAR PkgConfig::DMTX opencv_objdetect Threads::Threads)
    if(ZXING_FOUND)
        message(STATUS "Code Detection: + ZXing ${ZXING_VERSION} (Aztec Code, MaxiCode)")
        target_sources(VisionInspectionWizard PRIVATE backend/code/ZXingSupplementalEngine.cpp)
        target_compile_definitions(VisionInspectionWizard PRIVATE WITH_ZXING_SUPPORT)
        target_link_libraries(VisionInspectionWizard PRIVATE PkgConfig::ZXING)
    else()
        message(STATUS "Code Detection: no ZXing 2.x - Aztec Code and MaxiCode will not decode")
    endif()
else()
    message(STATUS "Code Detection: zbar / libdmtx / OpenCV objdetect not found - the tool will report that its engine is not available")
endif()

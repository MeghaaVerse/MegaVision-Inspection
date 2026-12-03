QT += core gui widgets
CONFIG += c++17
# C++17 <filesystem> (needed by OpenVINO 2025's headers) arrived in GCC 8.
# When the kit's g++ is older (this PC's /usr/bin/g++ points at g++-7), use
# the oldest installed g++ 8+ instead (closest to the system's C++ runtime), so
# the build works without changing the system default compiler or the kit.
linux-g++*:!isEmpty(QMAKE_GCC_MAJOR_VERSION):lessThan(QMAKE_GCC_MAJOR_VERSION, 8) {
    for(v, $$list(13 12 11 10 9 8)) {
        exists(/usr/bin/g++-$$v) {
            VIW_GXX = /usr/bin/g++-$$v
            VIW_GCC = /usr/bin/gcc-$$v
        }
    }
    !isEmpty(VIW_GXX) {
        message("Compiler: kit g++ is GCC $$QMAKE_GCC_MAJOR_VERSION (no C++17 <filesystem>) - using $$VIW_GXX")
        QMAKE_CXX = $$VIW_GXX
        QMAKE_LINK = $$VIW_GXX
        QMAKE_LINK_SHLIB = $$VIW_GXX
        exists($$VIW_GCC): QMAKE_CC = $$VIW_GCC
    }
}
TEMPLATE = app
TARGET = VisionInspectionWizard
HEADERS += $$PWD/backend/additional_algorithms/thread.h
SOURCES += $$PWD/backend/additional_algorithms/thread.cpp
SOURCES += main.cpp backend/sv_preprocessing.cpp \
    backend/additional_algorithms/algorithm_common.cpp \
    backend/additional_algorithms/edge_count.cpp \
    backend/additional_algorithms/spot_existence.cpp \
    backend/additional_algorithms/sv_gray_area.cpp \
    backend/additional_algorithms/sv_template_match.cpp \
    backend/additional_algorithms/sv_contour_match.cpp \
    backend/additional_algorithms/sv_vizbot_color_count.cpp \
    backend/additional_algorithms/sv_vizbot_color_contrast.cpp \
    backend/additional_algorithms/sv_vizbot_color_recognition.cpp \
    backend/additional_algorithms/sv_vizbot_color_measurement.cpp \
    backend/additional_algorithms/sv_vizbot_color_patch_count.cpp \
    backend/sv_line_detection.cpp \
    backend/circle_pa.cpp \
    backend/measurements/measurement_registry.cpp \
    backend/measurements/line_length.cpp \
    backend/measurements/line_angle.cpp \
    backend/measurements/line_straightness.cpp \
    backend/measurements/line_undulation.cpp \
    backend/measurements/line_max_deviation.cpp \
    backend/measurements/line_average_deviation.cpp \
    backend/measurements/line_rms_deviation.cpp \
    backend/measurements/line_roughness.cpp \
    backend/measurements/line_start_x.cpp \
    backend/measurements/line_start_y.cpp \
    backend/measurements/line_end_x.cpp \
    backend/measurements/line_end_y.cpp \
    backend/measurements/line_rate.cpp \
    backend/measurements/circle_radius.cpp \
    backend/measurements/circle_diameter.cpp \
    backend/measurements/circle_center_x.cpp \
    backend/measurements/circle_center_y.cpp \
    backend/measurements/circle_min_diameter.cpp \
    backend/measurements/circle_max_diameter.cpp \
    backend/measurements/circle_ovality.cpp \
    backend/measurements/circle_roundness.cpp \
    backend/measurements/circle_radial_rms.cpp \
    backend/measurements/circle_max_deviation.cpp \
    backend/measurements/circle_waviness.cpp \
    backend/measurements/circle_roughness.cpp \
    backend/measurements/circle_rate.cpp \
    backend/relationships/relationship_registry.cpp \
    backend/relationships/circle_circle_annular_thickness.cpp \
    backend/relationships/circle_circle_area_difference.cpp \
    backend/relationships/circle_circle_center_distance.cpp \
    backend/relationships/circle_circle_center_offset_x.cpp \
    backend/relationships/circle_circle_center_offset_y.cpp \
    backend/relationships/circle_circle_concentricity_2d.cpp \
    backend/relationships/circle_circle_diameter_difference.cpp \
    backend/relationships/circle_circle_internal_clearance.cpp \
    backend/relationships/circle_circle_min_distance.cpp \
    backend/relationships/circle_circle_overlap_depth.cpp \
    backend/relationships/circle_circle_radius_difference.cpp \
    backend/relationships/circle_circle_radius_ratio.cpp \
    backend/relationships/circle_circle_signed_clearance.cpp \
    backend/relationships/line_circle_center_distance.cpp \
    backend/relationships/line_circle_intersections.cpp \
    backend/relationships/line_circle_midpoint_distance.cpp \
    backend/relationships/line_circle_min_distance.cpp \
    backend/relationships/line_circle_tangency_error.cpp \
    backend/relationships/line_line_angle.cpp \
    backend/relationships/line_line_intersection.cpp \
    backend/relationships/line_line_max_endpoint_distance.cpp \
    backend/relationships/line_line_midpoint_distance.cpp \
    backend/relationships/line_line_min_distance.cpp \
    backend/relationships/line_line_parallelism.cpp \
    backend/relationships/line_line_perpendicularity.cpp \
    backend/relationships/line_line_signed_offset.cpp
HEADERS += backend/sv_preprocessing.h backend/sv_line_detection.h backend/circle_pa.h \
    backend/relationships/circle_circle_annular_thickness.h \
    backend/relationships/circle_circle_area_difference.h \
    backend/relationships/circle_circle_center_distance.h \
    backend/relationships/circle_circle_center_offset_x.h \
    backend/relationships/circle_circle_center_offset_y.h \
    backend/relationships/circle_circle_concentricity_2d.h \
    backend/relationships/circle_circle_diameter_difference.h \
    backend/relationships/circle_circle_internal_clearance.h \
    backend/relationships/circle_circle_min_distance.h \
    backend/relationships/circle_circle_overlap_depth.h \
    backend/relationships/circle_circle_radius_difference.h \
    backend/relationships/circle_circle_radius_ratio.h \
    backend/relationships/circle_circle_signed_clearance.h \
    backend/relationships/line_circle_center_distance.h \
    backend/relationships/line_circle_intersections.h \
    backend/relationships/line_circle_midpoint_distance.h \
    backend/relationships/line_circle_min_distance.h \
    backend/relationships/line_circle_tangency_error.h \
    backend/relationships/line_line_angle.h \
    backend/relationships/line_line_intersection.h \
    backend/relationships/line_line_max_endpoint_distance.h \
    backend/relationships/line_line_midpoint_distance.h \
    backend/relationships/line_line_min_distance.h \
    backend/relationships/line_line_parallelism.h \
    backend/relationships/line_line_perpendicularity.h \
    backend/relationships/line_line_signed_offset.h \
    backend/relationships/relationship_common.h \
    backend/relationships/relationship_extras.h \
    backend/relationships/relationship_registry.h
CONFIG += link_pkgconfig
# OpenCV from pkg-config, linking only the libraries that really exist. A
# leftover opencv4.pc from an older OpenCV can list modules a newer install no
# longer has (e.g. opencv_barcode, merged into objdetect in OpenCV 4.8), which
# would otherwise fail the link with "cannot find -lopencv_barcode".
VIW_CV_LIBDIR = $$system(pkg-config --variable=libdir opencv4)
INCLUDEPATH += $$system(pkg-config --cflags-only-I opencv4 | sed 's/-I//g')
LIBS += -L$$VIW_CV_LIBDIR
for(cvlib, $$list($$system(pkg-config --libs-only-l opencv4))) {
    cvname = $$replace(cvlib, ^-l, lib)
    exists($$VIW_CV_LIBDIR/$${cvname}.so): LIBS += $$cvlib
    else: message("OpenCV: skipping $$cvlib (listed by opencv4.pc but not installed in $$VIW_CV_LIBDIR)")
}
# Link only the OpenCV libraries actually used. Without this, highgui (and the
# Qt it was built with) is loaded even though nothing calls it; when that Qt
# differs from the kit's Qt, the app crashes at start-up (std::bad_alloc).
QMAKE_LFLAGS += -Wl,--as-needed

HEADERS += backend/additional_algorithms/algorithm_api.h \
    backend/additional_algorithms/feature_catalog.h \
    backend/additional_algorithms/edge_count.h \

HEADERS += backend/additional_algorithms/spot_existence.h
HEADERS += backend/additional_algorithms/sv_gray_area.h
HEADERS += backend/additional_algorithms/sv_template_match.h
HEADERS += backend/additional_algorithms/sv_contour_match.h
HEADERS += backend/additional_algorithms/sv_vizbot_color_count.h
HEADERS += backend/additional_algorithms/sv_vizbot_color_contrast.h
HEADERS += backend/additional_algorithms/sv_vizbot_color_recognition.h
HEADERS += backend/additional_algorithms/sv_vizbot_color_measurement.h
HEADERS += backend/additional_algorithms/sv_vizbot_color_patch_count.h
# Fixture / ROI Alignment (ported from vizbot)
SOURCES += backend/roi_geometry.cpp \
    backend/fixture/FixtureLocator.cpp \
    backend/fixture/sv_fixture.cpp \
    backend/fixture/roi_alignment.cpp
HEADERS += backend/roi_geometry.h \
    backend/fixture/FixtureLocator.h \
    backend/fixture/sv_fixture.h \
    backend/fixture/roi_alignment.h
# ---------------------------------------------------------------------------
# Self-contained build: everything the app needs ships in this folder.
#   third_party/onnxruntime-1.18.1   ONNX Runtime (x86_64 and aarch64)
#   models/ocr                       the OCR Tool's models
# The project's own path is written into a generated header so the app finds
# models/ocr wherever this folder was copied to.
# ---------------------------------------------------------------------------
!exists($$OUT_PWD/backend): mkpath($$OUT_PWD/backend)
VIW_PATHS_LINES = "$${LITERAL_HASH}pragma once" \
    "// Generated by qmake from VisionInspectionWizard.pro -- do not edit." \
    "$${LITERAL_HASH}define VIW_PROJECT_DIR \"$$PWD\""
write_file($$OUT_PWD/backend/project_paths.h, VIW_PATHS_LINES)|error("Cannot write $$OUT_PWD/backend/project_paths.h")
INCLUDEPATH += $$OUT_PWD/backend

# OCR Tool (vizbot ocr_tool). The tool itself is always built; its engine
# (backend/ocr, copied from vizbot) needs ONNX Runtime, and OpenVINO adds the
# faster engine. Without ONNX Runtime the project still builds and the OCR Tool
# reports that its engine is not available.
# The bundled ONNX Runtime is used by default; override with  qmake ORT_ROOT=/path
# (an install with include/ and lib/libonnxruntime.so), and  OPENVINO_ROOT=/path.
SOURCES += backend/ocr/sv_ocr_tool.cpp backend/fixture/RectifiedPatch.cpp
HEADERS += backend/ocr/sv_ocr_tool.h backend/fixture/RectifiedPatch.h
VIW_ARCH = $$QMAKE_HOST.arch
BUNDLED_ORT = $$PWD/third_party/onnxruntime-1.18.1
isEmpty(ORT_ROOT):exists($$BUNDLED_ORT/lib/$$VIW_ARCH/libonnxruntime.so.1.18.1) {
    ORT_INCLUDE = $$BUNDLED_ORT/include
    ORT_LIBDIR = $$BUNDLED_ORT/lib/$$VIW_ARCH
    ORT_LINK = $$ORT_LIBDIR/libonnxruntime.so.1.18.1
} else {
    isEmpty(ORT_ROOT): ORT_ROOT = /usr/local
    ORT_INCLUDE = $$ORT_ROOT/include
    ORT_LIBDIR = $$ORT_ROOT/lib
    ORT_LINK = -L$$ORT_LIBDIR -lonnxruntime
}
contains(VIW_ARCH, aarch64): OPENVINO_ARCH = aarch64
else: OPENVINO_ARCH = intel64
# OpenVINO: an Intel archive install (<root>/runtime/include, runtime/lib/<arch>).
# Without OPENVINO_ROOT: /opt/intel/openvino_2026.0.0, else the newest
# /opt/intel/openvino_<version> on this PC. The pip / Anaconda "openvino"
# package can NOT be used: it is built with the old C++ ABI
# (_GLIBCXX_USE_CXX11_ABI=0) and does not link with Qt and OpenCV.
OPENVINO_INCLUDE = $$OPENVINO_ROOT/runtime/include
isEmpty(OPENVINO_ROOT) {
    OPENVINO_ROOT = /opt/intel/openvino_2026.0.0
    !exists($$OPENVINO_ROOT/runtime/include/openvino/openvino.hpp) {
        for(cand, $$list($$files(/opt/intel/openvino_20*))) {
            exists($$cand/runtime/include/openvino/openvino.hpp):exists($$cand/runtime/lib/$$OPENVINO_ARCH/libopenvino.so): OPENVINO_ROOT = $$cand
        }
    }
}
OPENVINO_INCLUDE = $$OPENVINO_ROOT/runtime/include
OPENVINO_LIBDIR = $$OPENVINO_ROOT/runtime/lib/$$OPENVINO_ARCH
exists($$ORT_INCLUDE/onnxruntime_cxx_api.h) {
    message("OCR Tool: ONNX Runtime from $$ORT_LIBDIR")
    DEFINES += VIW_HAVE_OCR
    INCLUDEPATH += $$ORT_INCLUDE
    LIBS += $$ORT_LINK
    # Looked for first: the lib/ folder setup.sh installs next to the program
    # (the copy for THIS computer's CPU); then the copy in this project folder.
    QMAKE_LFLAGS += "-Wl,-rpath,\'\$$ORIGIN/lib\'"
    QMAKE_RPATHDIR += $$ORT_LIBDIR
    SOURCES += backend/ocr/Calibrate.cpp backend/ocr/CharClassifier.cpp backend/ocr/CharSegment.cpp \
        backend/ocr/CtcAlign.cpp backend/ocr/Exemplars.cpp backend/ocr/FontLibrary.cpp \
        backend/ocr/FormatTemplate.cpp backend/ocr/GlyphBoxes.cpp backend/ocr/GlyphSearch.cpp \
        backend/ocr/LineGrouper.cpp backend/ocr/OcrEngineFactory.cpp backend/ocr/OcrTeachService.cpp \
        backend/ocr/PaddleOcrEngine.cpp backend/ocr/ReadPipeline.cpp backend/ocr/VerifyString.cpp \
        backend/ocr/VerifyTool.cpp
    HEADERS += $$files(backend/ocr/*.h)
    exists($$OPENVINO_LIBDIR/libopenvino.so):exists($$OPENVINO_INCLUDE/openvino/openvino.hpp) {
        message("OCR Tool: OpenVINO found in $$OPENVINO_ROOT")
        DEFINES += VIZBOT_WITH_OPENVINO
        INCLUDEPATH += $$OPENVINO_INCLUDE
        # OpenVINO 2022-2023 headers still include the legacy Inference Engine ones.
        exists($$OPENVINO_INCLUDE/ie): INCLUDEPATH += $$OPENVINO_INCLUDE/ie
        # TBB, which libopenvino needs at run time, ships beside it in 2022-2023.
        # It MUST be that copy: another libtbb.so.2 on the loader's path (here
        # Anaconda's onnxruntime/capi, made system-wide by
        # /etc/ld.so.conf.d/ort_capi.conf) is a different TBB, and with CUDA in
        # the same process the heap is corrupted -- "corrupted double-linked
        # list" when the program exits. So the matching copy goes into lib/
        # beside the program, which the rpath searches first. Some installs have
        # it renamed libtbb.so.2.disabled; that file is used under its real name.
        VIW_OV_TBB = $$OPENVINO_ROOT/runtime/3rdparty/tbb/lib
        exists($$VIW_OV_TBB) {
            QMAKE_RPATHDIR += $$VIW_OV_TBB
            VIW_TBB_SRC =
            exists($$VIW_OV_TBB/libtbb.so.2.disabled): VIW_TBB_SRC = $$VIW_OV_TBB/libtbb.so.2.disabled
            exists($$VIW_OV_TBB/libtbb.so.2): VIW_TBB_SRC = $$VIW_OV_TBB/libtbb.so.2
            !isEmpty(VIW_TBB_SRC) {
                message("OCR Tool / Deep Learning: OpenVINO's own TBB is copied into lib/ beside the program")
                QMAKE_POST_LINK += mkdir -p $$shell_quote($$OUT_PWD/lib) && cp -f $$shell_quote($$VIW_TBB_SRC) $$shell_quote($$OUT_PWD/lib/libtbb.so.2)
                exists($$VIW_OV_TBB/libtbbmalloc.so.2): QMAKE_POST_LINK += && cp -f $$shell_quote($$VIW_OV_TBB/libtbbmalloc.so.2) $$shell_quote($$OUT_PWD/lib/libtbbmalloc.so.2)
            }
        }
        LIBS += -L$$OPENVINO_LIBDIR -lopenvino
        QMAKE_RPATHDIR += $$OPENVINO_LIBDIR
        SOURCES += backend/ocr/OpenvinoOcrEngine.cpp
    } else {
        message("OCR Tool: OpenVINO not found - the OCR Tool uses the paddle_ort engine")
    }
} else {
    message("OCR Tool: ONNX Runtime not found - the OCR Tool will report that its engine is not available")
}

# Deep Learning (vizbot segmentation, dl_classify, dl_anomaly): the plugins in
# backend/dl run ONNX models on ONNX Runtime (the OCR Tool's copy above), OpenCV
# dnn, and OpenVINO when the OCR block found it. nlohmann/json ships in
# third_party. Without ONNX Runtime or OpenCV dnn the three features build and
# report that their engine is not available.
SOURCES += backend/dl/sv_deep_learning_tool.cpp
HEADERS += backend/dl/sv_deep_learning_tool.h
VIW_OPENCV_LIBS = $$system(pkg-config --libs opencv4)
contains(DEFINES, VIW_HAVE_OCR):contains(VIW_OPENCV_LIBS, -lopencv_dnn) {
    message("Deep Learning: ONNX Runtime + OpenCV dnn")
    DEFINES += VIW_HAVE_DL
    INCLUDEPATH += $$PWD/third_party/nlohmann-json-3.11.3/include
    CONFIG += thread
    SOURCES += backend/dl/BackendRace.cpp backend/dl/ModelClasses.cpp backend/dl/OnnxShape.cpp \
        backend/dl/OpenvinoEngine.cpp backend/dl/OrtDevice.cpp \
        backend/dl/dl_nvidia_segmentation.cpp backend/dl/dl_nvidia_classify.cpp \
        backend/dl/dl_nvidia_anomaly.cpp
    HEADERS += backend/dl/BackendRace.h backend/dl/EngineCatalog.h backend/dl/FixtureBinding.h \
        backend/dl/ModelClasses.h backend/dl/OnnxShape.h backend/dl/OpenvinoEngine.h \
        backend/dl/OrtDevice.h backend/dl/QuantizeService.h backend/dl/programs_structures.h \
        backend/dl/sv_deep_learning_section.h backend/dl/dl_nvidia_segmentation.h \
        backend/dl/dl_nvidia_classify.h backend/dl/dl_nvidia_anomaly.h
} else {
    message("Deep Learning: ONNX Runtime or OpenCV dnn not found - the three features will report that their engine is not available")
}

# Code Detection (vizbot code_detection): the engine in backend/code reads 1D
# barcodes and QR / PDF417 with zbar and DataMatrix with libdmtx
# (apt: libzbar-dev libdmtx-dev); ZXing-C++ 2.x (apt: libzxing-dev) adds Aztec
# Code and MaxiCode. Without zbar + libdmtx the project still builds and the
# tool reports that its engine is not available.
SOURCES += backend/code/sv_code_detection_tool.cpp
HEADERS += backend/code/sv_code_detection_tool.h backend/tool_params.h
packagesExist(zbar libdmtx):contains(VIW_OPENCV_LIBS, -lopencv_objdetect) {
    message("Code Detection: zbar + libdmtx found")
    DEFINES += VIW_HAVE_CODE
    PKGCONFIG += zbar libdmtx
    CONFIG += thread
    SOURCES += backend/code/BarcodeDetector.cpp backend/code/CodeDetectionTool.cpp \
        backend/code/CodeEngineFactory.cpp backend/code/CodeFilter.cpp \
        backend/code/CodeRegionProposer.cpp backend/code/DataMatrixDetector.cpp \
        backend/code/SourceFrame.cpp backend/code/ZbarDmtxCodeEngine.cpp
    HEADERS += backend/code/BarcodeDetector.h backend/code/CodeDetectionParams.h \
        backend/code/CodeDetectionResult.h backend/code/CodeDetectionTool.h \
        backend/code/CodeEngineBase.h backend/code/CodeEngineFactory.h \
        backend/code/CodeFilter.h backend/code/CodeFilterModel.h \
        backend/code/CodeJudgeModel.h backend/code/CodeRegionProposer.h \
        backend/code/DataMatrixDetector.h backend/code/OverlayLabel.h \
        backend/code/SourceFrame.h backend/code/ZbarDmtxCodeEngine.h \
        backend/code/ZXingSupplementalEngine.h
    system(pkg-config --atleast-version=2.0 zxing) {
        message("Code Detection: ZXing found - Aztec Code and MaxiCode decode")
        DEFINES += WITH_ZXING_SUPPORT
        PKGCONFIG += zxing
        SOURCES += backend/code/ZXingSupplementalEngine.cpp
    } else {
        message("Code Detection: no ZXing 2.x - Aztec Code and MaxiCode will not decode")
    }
} else {
    message("Code Detection: zbar / libdmtx (or OpenCV objdetect) not found - the tool will report that its engine is not available")
}

HEADERS += flow_graph.h backend/additional_algorithms/contour_existence.h backend/additional_algorithms/scratch_detection.h backend/relationships/contour_relationships.h

RESOURCES += resources/page_help.qrc

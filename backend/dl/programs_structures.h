#pragma once
// ============================================================================
// VisionInspectionWizard: the slice of vizbot's plugin host that the three deep
// learning plugins (dl_nvidia_segmentation / _classify / _anomaly, copied
// unchanged into this folder) are written against.
// ----------------------------------------------------------------------------
// In vizbot this header pulls in inspection/PluginRegistry.h and
// domain/LegacyTypes.h. Here only what the plugins touch is declared, with the
// same names and types, so their code compiles as it is:
//
//   - `features`: one feature's recipe and result, filled and read back by
//     sv_deep_learning_tool.cpp (cParam = numbers, sParam = model path /
//     engine, tParam/tPick = class outputs, min/max = the judge, mParam/result/
//     decision = what came out);
//   - `common_variables1_args`: empty in vizbot too;
//   - the registration maps, which nothing here reads: the adapter calls each
//     plugin's caller directly, so they are inert placeholders.
// ============================================================================

#include <QString>
#include <QDebug>
#include <opencv2/opencv.hpp>

#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#define NoOfParts_for_subprogram 300
#define NoOfCamera_for_subprogram 300

using namespace std;
using namespace cv;

struct features
{
    bool recycleDecision = false;
    double min = 0;
    double max = 0;
    QString name;
    int cam_id = 1;
    int decision = 0;

    vector<QString> sParam;   // [2] engine ("ort"/"openvino"/"dnn"/""), [3] precision, [4] model path
    vector<double> cParam;    // the plugin's numbers, in its own order
    vector<double> mParam;    // [0], [1]: the measured value
    vector<double> iParam;
    vector<double> bParam;    // toggles (segmentation: [0] Use GPU, [1] TensorRT FP16)
    vector<QString> tParam;   // [0]: class outputs as JSON
    vector<QString> tPick;    // [0]: "classes" -- marks tParam[0] as the class table

    int fixture_found = 0;
    int use_fixture = 0;
    int defectCount = 0;
    QString result;
};

struct common_variables1_args {};

// Inert: see the header comment. Constant-initialised, so the plugins' static
// registration objects (when present) can never run before it exists.
struct viw_inert_registry {
    template <class T> void insert(T&&) {}
};
inline viw_inert_registry sv_func_map;

#pragma once
// ============================================================================
// Code Detection - vizbot's `code_detection` feature (1D barcodes, QR,
// DataMatrix, PDF417, Aztec, MaxiCode) adapted to this project's tools.
// ----------------------------------------------------------------------------
// The engine is vizbot's, copied unchanged into backend/code (CodeDetectionTool,
// BarcodeDetector = zbar, DataMatrixDetector = libdmtx, the ZXing supplement,
// the filter and judge). This file is only the glue vizbot keeps in
// programs/sv_code_detection.cpp, re-expressed for this project:
//
//   - the parameter surface: every vizbot parameter, with its labels, groups,
//     ranges, conditions and help text, in vizbot's numbering, stored in
//     DetectionFeature::extraParams (numbers, choice indices, toggles) and
//     DetectionFeature::textParams (the filter texts);
//   - run(): like every other tool here it receives the window's PREPROCESSED
//     crop of its source ROI (ROI-aligned when ROI Alignment is on) and one
//     rotatable detection area in that crop's coordinates. vizbot reads the
//     area rectified upright, decodes, filters, judges and sorts -- exactly
//     the same code path.
//
// Built without zbar + libdmtx (VIW_HAVE_CODE undefined) the same API compiles
// and reports that the code engine is not available.
// ============================================================================

#include <QString>
#include <QStringList>
#include <QVector>
#include <opencv2/core.hpp>

#include <functional>

#include "../tool_params.h"

namespace sv_code_detection {

using Kind = tool_params::Kind;
using Param = tool_params::Param;
using Group = tool_params::Group;
using tool_params::isShown;

// Number of extraParams / textParams slots the tool uses.
constexpr int kNumericSlots = 38;
constexpr int kTextSlots = 4;

const QVector<Group>& groups();
const QVector<Param>& params();
QVector<double> defaultNumbers();
QStringList defaultTexts();

// ---- availability -----------------------------------------------------------
bool available(QString* why = nullptr);

// ---- run ------------------------------------------------------------------------
struct Output {
    bool ran = false;        // the engine read the area (even if it found nothing)
    bool pass = false;       // the judge's verdict
    int count = 0;           // codes kept -- the tool's measured value
    double ms = 0;
    QString summary;         // the operator-facing headline
    QString detail;          // why it failed / what to change
    struct Code { QString type, text; double score = 0; };   // score 0-100
    QVector<Code> codes;     // in the chosen sort order
};

// Maps a point in the processed crop's coordinates to the overlay being drawn.
using ToOverlay = std::function<cv::Point2f(const cv::Point2f&)>;

// `processed`: the window's preprocessed crop of the source ROI (any channels).
// `area`: the detection area in that crop's coordinates.
// `overlay`/`toOverlay`: where to draw (may be empty to skip drawing).
Output run(int instanceId, const cv::Mat& processed, const cv::RotatedRect& area,
           const QVector<double>& numbers, const QStringList& texts,
           cv::Mat& overlay, const ToOverlay& toOverlay);

// Drop the cached engine of a removed feature.
void forget(int instanceId);

} // namespace sv_code_detection

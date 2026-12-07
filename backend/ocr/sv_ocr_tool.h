#pragma once
// ============================================================================
// OCR Tool - vizbot's `ocr_tool` feature (character-by-character verification)
// adapted to this project's tool architecture.
// ----------------------------------------------------------------------------
// The engine is vizbot's, copied unchanged into backend/ocr (VerifyTool, the
// PaddleOCR engines, the font library, segmentation, calibration and the teach
// service). This file is only the glue vizbot keeps in
// programs/sv_ocr_tool.cpp, re-expressed for this project:
//
//   - the parameter surface: vizbot's labels, groups, ranges, conditions and
//     help text, in vizbot's numbering, stored in DetectionFeature::extraParams
//     (numbers, choice indices, toggles) and a list of text values;
//   - run(): like every other tool here it receives the window's PREPROCESSED
//     crop of its source ROI (ROI-aligned when ROI Alignment is on) and a
//     region in that crop's coordinates. The region's pixels are rectified
//     upright -- exactly what vizbot hands VerifyTool -- and the verdict
//     follows vizbot's rules: a part passes only on a real verdict;
//   - Teacher: vizbot's OcrTeachService, fed the same upright region patch
//     the tool reads, so what is taught is what is later verified.
//
// Built without ONNX Runtime (VIW_HAVE_OCR undefined) the same API compiles
// and reports that the OCR engine is not available.
// ============================================================================

#include <QJsonArray>
#include <QJsonObject>
#include <QString>
#include <QStringList>
#include <QVector>
#include <opencv2/core.hpp>

#include <functional>

#include "../tool_params.h"
#include <memory>

namespace sv_ocr_tool {

// ---- parameter surface (shared table types: backend/tool_params.h) ---------
using Kind = tool_params::Kind;
using Param = tool_params::Param;
using Group = tool_params::Group;
using tool_params::isShown;

// The one toggle this project adds: show the Teach tab.
constexpr int kTrainModelSlot = 33;
// Row and size guards: one on/off switch (this project).
constexpr int kGuardsSlot = 35;
// Number of extraParams slots the tool uses.
constexpr int kNumericSlots = 36;
// Polar unwrap: how much of the ring, in degrees, centred on the text (this project).
constexpr int kPolarSpanSlot = 34;
// Text values: expected strings, format mask, charset, never-substitute,
// font library folder, OCR model folder.
constexpr int kTextSlots = 6;
constexpr int kFontLibrarySlot = 4;   // text slot
constexpr int kModelDirSlot = 5;      // text slot

const QVector<Group>& groups();
const QVector<Param>& params();
QVector<double> defaultNumbers();
QStringList defaultTexts();

// ---- availability -----------------------------------------------------------
bool available(QString* why = nullptr);
// Where the PaddleOCR models are looked for when the feature names no folder.
QString defaultModelDir();

// ---- run ------------------------------------------------------------------------
struct Output {
    bool ran = false;        // the engine produced a result for the region
    bool verdict = false;    // a real verdict was produced (not EVALUATION)
    bool pass = false;       // vizbot's rule: verdict AND every region passed
    bool experiment = false;
    int characters = 0;      // characters read -- the tool's measured value
    double ms = 0;
    QString summary;         // the operator-facing headline
    QString detail;          // the engine's explanation (why it passed / what to change)
    QString reading;         // what was read
    double meanScore = 0;    // mean character score, 0-1
    struct Character { QString text; double score = 0; };
    QVector<Character> characterList;   // each character read, with its score
};

// Maps a point in the processed crop's coordinates to the overlay being drawn.
using ToOverlay = std::function<cv::Point2f(const cv::Point2f&)>;

// `processed`: the window's preprocessed crop of the source ROI (any channels).
// `region`: the text region in that crop's coordinates.
// `frameArea`: pixel area of the whole working image (the region-size guard
// is a fraction of the FRAME, as in vizbot).
// `overlay`/`toOverlay`: where to draw (may be empty to skip drawing).
Output run(int instanceId, const cv::Mat& processed, const cv::RotatedRect& region,
           const QVector<double>& numbers, const QStringList& texts,
           bool roiAlignment, double frameArea,
           cv::Mat& overlay, const ToOverlay& toOverlay);

// Drop the cached engine of a removed feature.
void forget(int instanceId);

// The exact upright patch run() reads for `region` (BGR). Empty if unusable.
// With `numbers` (the tool's settings) Polar unwrap is honoured, so Teach cuts
// the same straightened strip that Run reads.
cv::Mat regionPatch(const cv::Mat& processed, const cv::RotatedRect& region,
                    const QVector<double>& numbers = QVector<double>());

// ---- teach ------------------------------------------------------------------------
// vizbot's OcrTeachService, with "the current frame" = the region patch.
class Teacher {
public:
    Teacher();
    ~Teacher();
    Teacher(const Teacher&) = delete;
    Teacher& operator=(const Teacher&) = delete;

    void setPatch(const cv::Mat& patchBgr);   // what Cut / Store work on
    // manualBoxes: [x, y, w, h] per character in the patch's pixels, drawn by
    // hand; empty means the automatic cut.
    QJsonObject preview(const QString& expected, bool singleCharacter, QString* error,
                        const QJsonArray& manualBoxes = QJsonArray());
    QJsonObject store(const QJsonObject& confirmation, QString* error);   // adds the frame/region fields
    QJsonObject census(const QString& library, QString* error) const;
    QJsonObject remove(const QString& library, int index, QString* error);
    QJsonObject calibrate(const QString& library, const QString& operatorName,
                          int minPresentations, bool experiment, QString* error);
    QString glyphImagePath(const QString& library, int index) const;
    QString previewImagePath(const QString& name) const;

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

// The look-alike pairs stamped and etched marking confuses (vizbot teachTab.ts).
bool isConfusable(const QString& character);
QString confusedWith(const QString& character);
QString nextPresentationId(const QString& current);
// vizbot teach.ts advice lines, for the font library summary.
QString presentationAdvice(const QJsonObject& census, int minimum);
QString regionAdvice(const QJsonObject& census);
QString degenerateAdvice(const QJsonObject& census);
QString classifierSummary(const QJsonObject& census);
QString cutSummary(const QJsonObject& preview);
QStringList thinCharacters(const QJsonObject& census);

} // namespace sv_ocr_tool

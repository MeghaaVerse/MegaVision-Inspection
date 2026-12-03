#pragma once
// ============================================================================
// sv_fixture - teach / locate a part fixture, ported from vizbot's
// programs/sv_fixture_locator.cpp with the OSM framework removed.
// ----------------------------------------------------------------------------
// The locating itself is FixtureLocator (copied verbatim from vizbot). This
// file carries the decisions vizbot wraps round it, kept identical so a part
// locates here the way it locates there:
//   - operator settings -> FixtureLocator::Params (buildParams), including the
//     detect-scale correction for frames narrower than the donor's 1920 px;
//   - the search window: margin % of the ROI on each side, 120 px floor,
//     300 % = whole image;
//   - teach = learn + a self check that the part can be found again on its
//     own image, with the suggested Min score / Threshold hints;
//   - locate = lazy re-learn from the stored reference image, resolution
//     guard, optional 180-degree arbitration, score gate.
//
// One fixture ROI, axis-aligned, drawn round the WHOLE part -- the standalone
// model. No pattern / orientation slots.
//
// The reference image is the single source of truth: the model is re-learned
// from it whenever the settings that shape learning (or the ROI) change, so a
// parameter change always takes effect and a reloaded project reproduces the
// identical model.
// ============================================================================

#include "FixtureLocator.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sv_fixture {

// Operator settings. Defaults are vizbot's xmlSnippet defaults.
struct Settings {
    double minMatchScore   = 40.0;   // 0-100; below this the fixture reports not found
    double angleRangeDeg   = 180.0;  // +/- search range; 180 = full turn
    int    thresholdVal    = 0;      // 0 = auto Otsu, -N = dark part, +N = bright part
    double searchMarginPct = 75.0;   // % of ROI added on EACH side; >= 300 = whole image
    int    morphKernel     = 3;      // CONTOUR close kernel: 1, 3, 5 or 7
    bool   useGradient     = false;  // GRADIENT fallback (never auto-enabled)
    bool   usePatch        = false;  // PATCH fallback (never auto-enabled)
    bool   contourSymmetric = false; // symmetric part: CONTOUR gives position only, angle fixed at 0
    // "AUTO" = the methods Teach's self test found reliable, in its order (or,
    // for a fixture taught before the self test existed, the classic order
    // AKAZE -> GRADIENT -> CONTOUR -> PATCH with the two fallback ticks).
    // "AKAZE" / "GRADIENT" / "CONTOUR" / "PATCH" = that method only.
    std::string method = "AUTO";
};

// How one method did in Teach's self test: the teach image turned to known
// angles and shifted (with some noise and a brightness change), so the right
// answer is known and a wrong angle is caught.
struct MethodCheck {
    std::string method;
    int    trials  = 0;
    int    correct = 0;     // found, at the right position and angle
    int    wrong   = 0;     // reported found, but at a wrong position / angle
    int    missed  = 0;     // reported not found
    double avgMs   = 0.0;
    bool   tested  = false; // false = skipped (two reliable methods already)
    std::string note;
    bool reliable() const { return tested && trials > 0 && wrong == 0 && correct * 4 >= trials * 3; }
};

// Whatever was taught, plus the learned locator built from it.
struct Model {
    cv::Mat  reference;   // grey working image at teach time
    cv::Rect roi;         // ROI the reference was taught with
    // Built lazily from reference+roi+settings; rebuilt when any of them change.
    std::shared_ptr<FixtureLocator> locator;
    std::string signature;   // settings signature the locator was built with
    cv::Rect    builtRoi;
    // From Teach's self test: the methods Auto tries, in order (empty =
    // taught before the self test existed: classic order), and the table
    // behind it for the info box. Saved with the project.
    std::vector<std::string> plan;
    std::string checkSummary;
    // Cached edge picture of the taught part, for the pose check.
    cv::Mat  verifyRef;
    cv::Rect verifyRoi;

    bool taught() const { return !reference.empty() && roi.area() > 0; }
    void clear() { *this = Model(); }
};

struct TeachReport {
    bool        ok = false;        // learned AND re-found at >= Min score
    bool        located = false;   // re-found at all (may be under Min)
    double      score = 0.0;
    std::string method;
    int         keypoints = 0;
    double      suggestedMin = 0.0;
    cv::Rect    search;            // window Run mode will hunt inside
    std::string message;           // operator-facing verdict
    std::string methods;           // each method tried on its own, e.g. "AKAZE 87.8% | CONTOUR failed | PATCH 99.0%"
    std::vector<MethodCheck> checks;   // the self test, one row per method
    std::vector<std::string> plan;     // what Auto will try, in order
};

// One consumer's verdict on one candidate pose (vizbot OrientationScore).
struct Orientation {
    bool        available = false;  // a taught consumer could judge this pose
    bool        found = false;      // its tool matched at all
    double      score = 0.0;        // 0-100
    double      okMin = 0.0;        // the consumer's own minimum
    std::string judge;              // its name, for the log
};
using OrientationJudge = std::function<Orientation(const FixtureTransform&)>;

struct LocateResult {
    FixtureTransform t;           // base (teach) -> this image
    bool        found = false;    // located AND passed the score gate
    double      score = 0.0;
    cv::Rect    search;
    std::string message;
    // The pose check: how well the located part matches the taught picture
    // (0-100, edge correlation), and the methods tried before the one used.
    double      checkScore = -1.0;   // -1 = not checked (position-only CONTOUR)
    std::string tried;               // e.g. "CONTOUR: wrong angle (check 12)"
    // Found, but no method's answer was clearly better than other angles (a
    // near-round part with faint marks): the POSITION is reliable, the angle
    // may not be.
    bool        angleUnclear = false;
    // Not found only because of Min score: the best such score, and whether
    // the pose check said it was the taught part (for Test on folder's
    // Min score suggestion).
    double      underMinScore = 0.0;
    std::string underMinMethod;
    bool        underMinLooksRight = false;
    double      ms = 0.0;
};

// The pose check on its own: does `t` put the taught part where the image
// shows it? Compares the straightened part with the taught one, and with the
// same spot turned by other angles; a pose that some other angle beats, or
// that hardly matches at all, is wrong.
struct PoseCheck { bool ok = false; double score = 0.0; double bestOther = 0.0; double bestOtherAngle = 0.0; double bestOtherScale = 1.0; bool decisive = false; };
PoseCheck checkPose(const cv::Mat& image, Model& model, const FixtureTransform& t);

// The taught box cut out of `image` and turned back to the teach position
// with `t` (BGR, for display) -- every good result looks like the teach box.
cv::Mat straighten(const cv::Mat& image, const cv::Rect& roi, const FixtureTransform& t);

// Live preview of what Teach will learn from the fixture box, with the
// current settings: the part with AKAZE's points, CONTOUR's black/white
// outline (Threshold + Morph kernel), and the edges GRADIENT and the pose
// check use. Each picture is BGR, at most `maxSide` px. Cheap enough to
// redraw while the operator drags the box or changes a setting.
struct Preview {
    cv::Mat part, outline, edges;
    int    keypoints = 0;
    int    autoThreshold = 0;        // the signed cut Auto picks (0 = no clear cut)
    bool   thresholdIsAuto = true;
    double outlineAreaPct = 0.0;     // largest outline, % of the box
    int    outlinePieces = 0;        // separate outlines found
    int    outlineSidesTouched = 0;  // box sides the largest outline runs into
    double edgeCoverPct = 0.0;       // % of the box with clear edges
    // One line per view, operator's terms; level 0 good, 1 caution, 2 problem.
    std::string partHint, outlineHint, edgesHint;
    int partLevel = 0, outlineLevel = 0, edgesLevel = 0;
};
Preview preview(const cv::Mat& image, const cv::Rect& roi, const Settings& s, int maxSide = 360);

cv::Rect searchWindow(const cv::Rect& roi, const Settings& s, const cv::Size& frame);

// Teach on `image` (the working image, any channel count). Replaces `model`
// even when the self check fails -- the operator can then adjust settings and
// the lazy re-learn picks them up -- but only reports ok when it passes.
TeachReport teach(const cv::Mat& image, const cv::Rect& roi, const Settings& s, Model& model);

// Locate the taught part in `image`. `judge`, when given, arbitrates a
// 180-degree flip exactly as vizbot's template consumer does.
LocateResult locate(const cv::Mat& image, const Settings& s, Model& model,
                    const OrientationJudge& judge = OrientationJudge());

// Overlays, drawn the way vizbot draws them.
void drawTeach(cv::Mat& bgrOverlay, const cv::Rect& roi, const TeachReport& r);
void drawLocated(cv::Mat& bgrOverlay, const cv::Rect& roi, const LocateResult& r);

} // namespace sv_fixture

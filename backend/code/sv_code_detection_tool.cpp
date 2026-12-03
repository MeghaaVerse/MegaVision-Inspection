#include "sv_code_detection_tool.h"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <map>
#include <memory>
#include <mutex>

#ifdef VIW_HAVE_CODE
#include "CodeDetectionTool.h"
#include "OverlayLabel.h"
#endif

namespace sv_code_detection {

// ============================================================================
// Parameter surface -- vizbot programs/sv_code_detection.h, in its numbering:
//   extraParams[0..7]   = cParam1..8    (numbers)
//   extraParams[8..12]  = dParam1..5    (choice index)
//   extraParams[13..37] = bParam1..25   (toggles)
//   texts[0..3]         = tParam1..4    (filter texts)
// ============================================================================
namespace {
constexpr int C = 0, D = 8, B = 13;

const QString kArea    = QStringLiteral("Detection area");
const QString kOneD    = QStringLiteral("1D codes");
const QString kTwoD    = QStringLiteral("2D codes");
const QString kFilter  = QStringLiteral("Filter rule");
const QString kJudge   = QStringLiteral("Judge method");
const QString kResults = QStringLiteral("Results");
const QString kEngine  = QStringLiteral("Engine");

// The values vizbot stores for each choice, in the order they are offered.
const QStringList kPolarityValues = { "BLACK_ON_WHITE", "WHITE_ON_BLACK", "ANY" };
const QStringList kJudgeValues    = { "CODE_EXISTENCE", "MIN_SCORE", "JUDGE_BY_QUANTITY" };
const QStringList kSortValues     = { "X ascending", "X descending", "Y ascending", "Y descending",
                                      "Score ascending", "Score descending", "Angle ascending",
                                      "Angle descending", "Detection area order" };
const QStringList kEngineValues   = { "zbar_dmtx" };

Param number(int slot, const QString& group, const QString& label, double init, double lo, double hi,
             int showSlot = -1, QVector<int> showValues = {})
{
    Param p; p.kind = Kind::Number; p.slot = slot; p.group = group; p.label = label;
    p.initial = init; p.lo = lo; p.hi = hi; p.showSlot = showSlot; p.showValues = showValues;
    return p;
}
Param choice(int slot, const QString& group, const QString& label, const QStringList& options, int init)
{
    Param p; p.kind = Kind::Choice; p.slot = slot; p.group = group; p.label = label;
    p.choices = options; p.initial = init; p.lo = 0; p.hi = options.size() - 1;
    return p;
}
Param toggle(int slot, const QString& group, const QString& label, bool init,
             int showSlot = -1, QVector<int> showValues = {})
{
    Param p; p.kind = Kind::Toggle; p.slot = slot; p.group = group; p.label = label;
    p.initial = init ? 1 : 0; p.lo = 0; p.hi = 1; p.showSlot = showSlot; p.showValues = showValues;
    return p;
}
Param textParam(int slot, const QString& label, int showSlot)
{
    Param p; p.kind = Kind::Text; p.slot = slot; p.group = kFilter; p.label = label;
    p.showSlot = showSlot; p.showValues = { 1 };
    return p;
}
} // namespace

const QVector<Group>& groups()
{
    static const QVector<Group> g = {
        { kArea, QStringLiteral(
              "The area this tool reads: the rotatable box on the image. Keep it a little larger than the code, "
              "including its quiet zone (the blank margin a scanner needs).\n\n"
              "Codes are found anywhere inside the box, so one generous box beats a tight one. A box that also "
              "covers busy printing costs time: every decoding pass runs over whatever is inside it.\n\n"
              "To read codes in another place, add another Code Detection. Turn on ROI Alignment (above) to "
              "make the box follow the part located by the window's fixture.") },
        { kOneD, QStringLiteral(
              "Which one-dimensional barcodes to look for, how many, and how they are printed.\n\n"
              "Turn OFF the types you do not use. Each enabled symbology is another pattern the decoder tries on "
              "every pass, so a short list is faster and rejects fewer look-alikes.\n\n"
              "Code number caps how many 1D codes are kept in the area. Set it to the number you expect; 0 means "
              "ignore 1D codes entirely.\n\n"
              "Polarity: normal printing is a dark code on a light background. Choose white-on-black for "
              "laser-marked or inverted labels, or Any when both appear.") },
        { kTwoD, QStringLiteral(
              "Which two-dimensional codes to look for.\n\n"
              "QR and DataMatrix are the common ones; DataMatrix is the small square used on components and PCBs. "
              "PDF417 is the stacked rectangle on ID cards. Aztec and MaxiCode decode through ZXing.\n\n"
              "All five are ON by default, as in the standalone tool. Each type you leave on is searched for on "
              "every image, so turning off what the part does not carry still saves time -- an absent DataMatrix "
              "costs up to about a second.\n\n"
              "Code number caps how many 2D codes are kept, and it is the bigger lever: the scan stops as soon as "
              "it holds that many codes, so a number higher than what the part carries makes every enhancement "
              "phase run.\n\n"
              "TWO SETTINGS HERE DO NOTHING WITH THIS ENGINE, and are kept because the standalone tool has them: "
              "QR distortion is never read by any decoder, and the 2D polarity is overridden -- the decoder has one "
              "polarity knob and the 1D setting drives it, so set polarity there.\n\n"
              "Downsampling does work: it speeds up large images by decoding a reduced copy, at the cost of small "
              "or low-contrast codes.") },
        { kFilter, QStringLiteral(
              "Accept only codes whose text matches these rules. Every rule you switch on must pass; a code that "
              "fails is treated as if it was never read.\n\n"
              "Use this to ignore other codes that share the field of view -- a carton label next to the part, a "
              "fixture's own asset tag.\n\n"
              "Digits only and letters only cannot both be on: nothing can satisfy both, so the pair rejects "
              "everything.") },
        { kJudge, QStringLiteral(
              "How the reading becomes OK or NG.\n\n"
              "Code existence passes when at least one code survives the filter. Switch \"Existence is OK\" off to "
              "invert it -- passing only when NO code is present, which is how you check that a label was removed.\n\n"
              "Min score passes when every surviving code scores at least the threshold. zbar and libdmtx report a "
              "decode as certain or not, so scores are 100 or 0 in practice; this is mainly useful as a "
              "present/absent test.\n\n"
              "Quantity passes when the number of codes falls within the range -- the check for \"every one of the "
              "six labels is there\".") },
        { kResults, QStringLiteral(
              "Sort type fixes the order codes are reported and drawn in. Position orders (X or Y) are the stable "
              "choice: they stay the same image to image, so the first result is always the same physical code. "
              "Score orders move things around whenever a decode differs.\n\n"
              "Draw overlay puts each code's box and text on the image. Turn it off for the fastest possible cycle.") },
        { kEngine, QStringLiteral(
              "zbar_dmtx is zbar (1D, QR, PDF417) plus libdmtx (DataMatrix), with ZXing for Aztec and MaxiCode "
              "when it was found at build time.\n\n"
              "Algorithm timeout bounds one area's decoding. The standalone tool's default is two minutes, raised "
              "after a large multi-code image was measured taking over a minute in its first phase alone. On an "
              "inspection line you want this far lower -- a timeout is an image that never finishes -- so treat "
              "it as a safety net, not a tuning knob.") },
    };
    return g;
}

const QVector<Param>& params()
{
    static const QVector<Param> p = [] {
        QVector<Param> v;
        // ---- 1D codes ----
        v << number(C + 0, kOneD, "Code number (max kept)", 10, 0, 400)
          << choice(D + 0, kOneD, "Polarity", { "Black code on white", "White code on black", "Any" }, 0);
        const char* oneD[] = { "Code 39", "Code 128", "Code 93", "Codabar", "EAN-8", "EAN-13", "UPC-A", "UPC-E", "ITF-25" };
        for (int k = 0; k < 9; ++k) v << toggle(B + k, kOneD, oneD[k], true);
        // ---- 2D codes ----
        v << number(C + 1, kTwoD, "Code number (max kept)", 5, 0, 400)
          << choice(D + 1, kTwoD, "Polarity (the 1D setting drives both - see help)",
                    { "Black code on white", "White code on black", "Any" }, 2);
        const char* twoD[] = { "QR Code", "DataMatrix", "PDF417", "Aztec Code", "MaxiCode" };
        for (int k = 0; k < 5; ++k) v << toggle(B + 9 + k, kTwoD, twoD[k], true);
        v << toggle(B + 14, kTwoD, "Allow QR distortion (no effect with this engine)", false)
          << toggle(B + 15, kTwoD, "Downsampling (faster on large images)", false);
        // ---- Filter rule ----
        v << toggle(B + 17, kFilter, "Filter by code length", false)
          << number(C + 5, kFilter, "Min length", 0, 0, 300, B + 17, { 1 })
          << number(C + 6, kFilter, "Max length", 300, 0, 300, B + 17, { 1 })
          << toggle(B + 18, kFilter, "Starts with", false)
          << textParam(0, "Starts with", B + 18)
          << toggle(B + 19, kFilter, "Ends with", false)
          << textParam(1, "Ends with", B + 19)
          << toggle(B + 20, kFilter, "Includes", false)
          << textParam(2, "Includes", B + 20)
          << toggle(B + 21, kFilter, "Excludes", false)
          << textParam(3, "Excludes", B + 21)
          << toggle(B + 22, kFilter, "Digits only", false)
          << toggle(B + 23, kFilter, "Letters only", false);
        // ---- Judge method ----
        v << choice(D + 2, kJudge, "Judge method", { "Code existence", "Min score", "Judge by quantity" }, 0)
          << toggle(B + 16, kJudge, "Existence is OK (off: pass only when NO code is found)", true, D + 2, { 0 })
          << number(C + 2, kJudge, "Min score (%)", 50, 0, 100, D + 2, { 1 })
          << number(C + 3, kJudge, "Min number of codes", 1, 0, 400, D + 2, { 2 })
          << number(C + 4, kJudge, "Max number of codes", 10, 0, 400, D + 2, { 2 });
        // ---- Results ----
        v << choice(D + 3, kResults, "Sort results by", kSortValues, 0)
          << toggle(B + 24, kResults, "Draw code boxes on the overlay", true);
        // ---- Engine ----
        v << choice(D + 4, kEngine, "Decoding engine", kEngineValues, 0)
          << number(C + 7, kEngine, "Algorithm timeout (ms)", 120000, 100, 600000);
        return v;
    }();
    return p;
}

QVector<double> defaultNumbers()
{
    QVector<double> n(kNumericSlots, 0.0);
    for (const Param& p : params())
        if (p.kind == Kind::Number || p.kind == Kind::Choice || p.kind == Kind::Toggle)
            n[p.slot] = p.initial;
    return n;
}

QStringList defaultTexts()
{
    QStringList t;
    for (int k = 0; k < kTextSlots; ++k) t << QString();
    return t;
}

bool available(QString* why)
{
#ifdef VIW_HAVE_CODE
    Q_UNUSED(why);
    return true;
#else
    if (why) *why = QStringLiteral("Code engine not available in this build (zbar and libdmtx were not found when it "
                                   "was built - run setup.sh, or: sudo apt install libzbar-dev libdmtx-dev).");
    return false;
#endif
}

// ============================================================================
// Engine
// ============================================================================
namespace {
cv::Point2f mapped(const ToOverlay& to, const cv::Point2f& p) { return to ? to(p) : p; }

std::vector<cv::Point> outline(const cv::RotatedRect& r, const ToOverlay& to)
{
    cv::Point2f c[4];
    r.points(c);
    std::vector<cv::Point> poly;
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f q = mapped(to, c[i]);
        poly.emplace_back(int(std::lround(q.x)), int(std::lround(q.y)));
    }
    return poly;
}

void drawFailure(cv::Mat& overlay, const ToOverlay& to, const cv::RotatedRect& area, const QString& message)
{
    if (overlay.empty()) return;
    const cv::Scalar red(0, 0, 255);
    const auto poly = outline(area, to);
    cv::polylines(overlay, poly, true, red, 2, cv::LINE_AA);
    const cv::Rect anchor = cv::boundingRect(poly);
    cv::putText(overlay, ("Code Detection: " + message).toStdString(),
                cv::Point(std::max(0, anchor.x), std::max(20, anchor.y - 8)),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, red, 2);
}
} // namespace

#ifdef VIW_HAVE_CODE
namespace {
std::map<int, std::shared_ptr<CodeDetectionTool>> g_tools;
std::mutex g_toolsMutex;

// One tool per feature: the engine holds zbar / libdmtx state worth keeping
// between images, and two code features must not share it.
std::shared_ptr<CodeDetectionTool> toolFor(int id)
{
    std::lock_guard<std::mutex> lock(g_toolsMutex);
    auto it = g_tools.find(id);
    if (it != g_tools.end()) return it->second;
    auto fresh = std::make_shared<CodeDetectionTool>();
    g_tools[id] = fresh;
    return fresh;
}

double num(const QVector<double>& n, int slot, double fallback) { return slot < n.size() ? n[slot] : fallback; }
bool on(const QVector<double>& n, int slot, bool fallback) { return slot < n.size() ? n[slot] != 0 : fallback; }
QString pick(const QVector<double>& n, int slot, const QStringList& values, int fallback)
{
    int v = slot < n.size() ? int(std::lround(n[slot])) : fallback;
    if (v < 0 || v >= values.size()) v = fallback;
    return values[v];
}
QString text(const QStringList& t, int slot) { return slot < t.size() ? t[slot] : QString(); }

/*
 * Every parameter -> CodeDetectionParams: vizbot's readWidgets(), slot for
 * slot. The one detection area is this tool's box.
 */
CodeDetectionParams readParams(const QVector<double>& n, const QStringList& t, const cv::RotatedRect& area)
{
    CodeDetectionParams p;
    RotatedROI r;
    r.centerX = area.center.x;
    r.centerY = area.center.y;
    r.width   = area.size.width;
    r.height  = area.size.height;
    r.angle   = -area.angle;   // RotatedROI is CCW-positive, OpenCV CW-positive
    p.detectionAreas = { r };

    static const char* kOneD[] = { "Code39", "Code128", "Code93", "Codabar",
                                   "EAN8", "EAN13", "UPCA", "UPCE", "ITF25" };
    p.oneDCodeTypes.clear();
    for (int i = 0; i < 9; ++i)
        if (on(n, B + i, true)) p.oneDCodeTypes << QLatin1String(kOneD[i]);
    p.oneDCodeNumber = int(num(n, C + 0, 10));
    p.oneDPolarity   = codePolarityFromString(pick(n, D + 0, kPolarityValues, 0));

    static const char* kTwoD[] = { "QRCode", "DMCode", "PDF417", "AztecCode", "MaxiCode" };
    p.twoDCodeTypes.clear();
    for (int i = 0; i < 5; ++i)
        if (on(n, B + 9 + i, true)) p.twoDCodeTypes << QLatin1String(kTwoD[i]);
    p.twoDCodeNumber      = int(num(n, C + 1, 5));
    p.twoDPolarity        = codePolarityFromString(pick(n, D + 1, kPolarityValues, 2));
    p.qrDistortionAllowed = on(n, B + 14, false);
    p.downsamplingEnabled = on(n, B + 15, false);

    p.judgeMethod = codeJudgeMethodFromString(pick(n, D + 2, kJudgeValues, 0));
    p.judgeParams.existenceIsOk = on(n, B + 16, true);
    p.judgeParams.minScore      = float(num(n, C + 2, 50.0));
    p.judgeParams.quantityMin   = int(num(n, C + 3, 1));
    p.judgeParams.quantityMax   = int(num(n, C + 4, 10));

    p.filterRule.codeLengthEnabled = on(n, B + 17, false);
    p.filterRule.minLength         = int(num(n, C + 5, 0));
    p.filterRule.maxLength         = int(num(n, C + 6, 300));
    p.filterRule.startWithEnabled  = on(n, B + 18, false);
    p.filterRule.startWith         = text(t, 0);
    p.filterRule.endWithEnabled    = on(n, B + 19, false);
    p.filterRule.endWith           = text(t, 1);
    p.filterRule.includeEnabled    = on(n, B + 20, false);
    p.filterRule.include           = text(t, 2);
    p.filterRule.excludeEnabled    = on(n, B + 21, false);
    p.filterRule.exclude           = text(t, 3);
    p.filterRule.digitOnlyEnabled  = on(n, B + 22, false);
    p.filterRule.letterOnlyEnabled = on(n, B + 23, false);

    p.sortType           = kSortValues.indexOf(pick(n, D + 3, kSortValues, 0));
    p.drawOverlay        = on(n, B + 24, true);
    p.engineType         = pick(n, D + 4, kEngineValues, 0);
    p.algorithmTimeoutMs = int(num(n, C + 7, 120000));
    return p;
}

// Why the area kept no code -- vizbot's overlay reasons.
QString areaReason(const CodeDetectionTool::AreaReadout& a)
{
    if (a.unreadable) return QStringLiteral("Area is outside the image");
    if (a.filtered > 0) return QStringLiteral("%1 code(s) read, rejected by the filter").arg(a.filtered);
    if (a.capped > 0) return QStringLiteral("%1 code(s) over the code number").arg(a.capped);
    return QStringLiteral("No code found in this area");
}

/*
 * vizbot's CodeDetectionTool::drawOverlayOnMat, point for point, but through
 * `to`: the engine works in the crop, the overlay may be the whole frame (and
 * the crop may be aligned to a moved part).
 */
void drawResult(cv::Mat& overlay, const ToOverlay& to, const CodeDetectionResult& result,
                const std::vector<CodeDetectionTool::AreaReadout>& areas)
{
    const cv::Scalar pass(0, 220, 0), fail(0, 0, 255);
    const double scale = std::max(0.4, overlay.cols / 1600.0 * 0.6);
    const int thickness = std::max(1, overlay.cols / 900);

    const auto label = [&](const std::string& s, const std::vector<cv::Point>& polygon, const cv::Scalar& colour) {
        int baseline = 0;
        const cv::Size size = cv::getTextSize(s, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline);
        const cv::Point origin = overlayLabelOrigin(polygon, size, baseline, overlay.size());
        const cv::Rect backing(origin.x, origin.y - size.height - 2, size.width + 6, size.height + baseline + 4);
        const cv::Rect clipped = backing & cv::Rect(0, 0, overlay.cols, overlay.rows);
        if (clipped.area() > 0) overlay(clipped) *= 0.35;
        cv::putText(overlay, s, origin, cv::FONT_HERSHEY_SIMPLEX, scale, colour, thickness);
    };

    for (const auto& a : areas) {
        const auto poly = outline(a.area.toRotatedRect(), to);
        cv::polylines(overlay, poly, true, result.overallStatus ? pass : fail, thickness);
        if (a.kept == 0) label(areaReason(a).toStdString(), poly, fail);
    }
    for (const CodeRegionResult& r : result.regions) {
        const cv::Scalar colour = r.judgePass ? pass : fail;
        const auto poly = outline(r.codeArea.toRotatedRect(), to);
        cv::polylines(overlay, poly, true, colour, thickness);
        label((r.codeType + QStringLiteral(": ") + r.codeInfo).toStdString(), poly, colour);
    }
}

// What to tell the operator when the part did not pass.
QString failureDetail(const CodeDetectionParams& p, const CodeDetectionResult& r,
                      const std::vector<CodeDetectionTool::AreaReadout>& areas)
{
    const int n = int(r.regions.size());
    switch (p.judgeMethod) {
    case CodeJudgeMethod::CODE_EXISTENCE:
        if (!p.judgeParams.existenceIsOk && n > 0)
            return QStringLiteral("A code was found; this check passes only when there is none (\"Existence is OK\" is off).");
        break;
    case CodeJudgeMethod::MIN_SCORE:
        if (n > 0)
            return QStringLiteral("Lowest code score %1 is below the minimum %2.")
                .arg(double(r.similarity), 0, 'f', 0).arg(double(p.judgeParams.minScore), 0, 'f', 0);
        break;
    case CodeJudgeMethod::JUDGE_BY_QUANTITY:
        if (n > 0)
            return QStringLiteral("%1 code(s) read; expected %2 to %3.")
                .arg(n).arg(p.judgeParams.quantityMin).arg(p.judgeParams.quantityMax);
        break;
    }
    if (!areas.empty() && areas.front().kept == 0) {
        const auto& a = areas.front();
        if (a.unreadable) return QStringLiteral("The detection area is outside the image - move it onto the image.");
        if (a.filtered > 0) return areaReason(a) + QStringLiteral(" - check the Filter rule.");
        if (a.capped > 0) return areaReason(a) + QStringLiteral(" - raise the code number.");
        return QStringLiteral("No code found. Keep the box a little larger than the code (include its quiet zone), "
                              "check that the code's type is switched on and the 1D polarity matches the print.");
    }
    return QString();
}
} // namespace
#endif

void forget(int instanceId)
{
#ifdef VIW_HAVE_CODE
    std::lock_guard<std::mutex> lock(g_toolsMutex);
    g_tools.erase(instanceId);
#else
    Q_UNUSED(instanceId);
#endif
}

Output run(int instanceId, const cv::Mat& processed, const cv::RotatedRect& area,
           const QVector<double>& numbers, const QStringList& texts,
           cv::Mat& overlay, const ToOverlay& toOverlay)
{
    Output out;
#ifndef VIW_HAVE_CODE
    Q_UNUSED(instanceId); Q_UNUSED(processed); Q_UNUSED(numbers); Q_UNUSED(texts);
    available(&out.summary);
    drawFailure(overlay, toOverlay, area, QStringLiteral("engine not available"));
    return out;
#else
    if (processed.empty()) {
        out.summary = QStringLiteral("Code Detection: empty image");
        return out;
    }
    if (area.size.width < 8 || area.size.height < 8) {
        out.summary = QStringLiteral("Code Detection: the detection area is too small - draw it round the code");
        drawFailure(overlay, toOverlay, area, QStringLiteral("area too small"));
        return out;
    }

    const CodeDetectionParams p = readParams(numbers, texts, area);
    auto tool = toolFor(instanceId);
    tool->setParams(p);
    if (!tool->initialize()) {
        out.summary = QStringLiteral("Code Detection: %1").arg(
            tool->lastError().isEmpty() ? QStringLiteral("code engine unavailable") : tool->lastError());
        drawFailure(overlay, toOverlay, area, out.summary);
        return out;
    }

    // Any channel layout / depth in; the engine wants 8-bit BGR.
    cv::Mat bgr;
    if (processed.depth() != CV_8U) processed.convertTo(bgr, CV_8U); else bgr = processed;
    if (bgr.channels() == 1) cv::cvtColor(bgr, bgr, cv::COLOR_GRAY2BGR);
    else if (bgr.channels() == 4) cv::cvtColor(bgr, bgr, cv::COLOR_BGRA2BGR);

    // The crop is already where the part is (ROI Alignment), so the engine's
    // own fixture transform is the identity; it draws nothing itself.
    cv::Mat noOverlay;
    std::unique_ptr<CodeDetectionResult> r(tool->run(bgr, FixtureTransform(), noOverlay, nullptr));
    const auto& areas = tool->lastReadouts();

    out.ms = r->executionTimeMs;
    if (r->moduleStatus == CodeStatus::ERROR) {
        out.summary = QStringLiteral("Code Detection: %1").arg(r->moduleStatusString);
        drawFailure(overlay, toOverlay, area, r->moduleStatusString);
        return out;
    }
    out.ran = true;
    out.pass = r->overallStatus;
    out.count = r->codeQuantity;
    for (const CodeRegionResult& c : r->regions)
        out.codes.push_back({ c.codeType, c.codeInfo, double(c.codeScore) });

    QStringList shown;
    for (const auto& c : out.codes) shown << QStringLiteral("%1 \"%2\"").arg(c.type, c.text);
    out.summary = QStringLiteral("%1 - %2").arg(out.pass ? QStringLiteral("OK") : QStringLiteral("NG"),
        out.codes.isEmpty() ? QStringLiteral("no code read")
                            : QStringLiteral("%1 code(s): %2").arg(out.count).arg(shown.join(QStringLiteral(", "))));
    if (!out.pass) out.detail = failureDetail(p, *r, areas);

    if (p.drawOverlay && !overlay.empty())
        drawResult(overlay, toOverlay, *r, areas);
    return out;
#endif
}

} // namespace sv_code_detection

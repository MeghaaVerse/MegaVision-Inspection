#include "sv_fixture.h"

#include <opencv2/features2d.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <vector>

namespace sv_fixture {
namespace {

// Search margin at or above this means "search the whole image".
const double kWholeImageMarginPct = 300.0;
// Width of the frames the donor's akaze_detect_scale was tuned on.
const double kDonorFrameWidth = 1920.0;
// Floor on the padding, in pixels: mounting/vibration tolerance does not
// scale down with the box the operator drew.
const int kMinSearchPadPx = 120;
// The standalone's flip margin, in score points.
const double kFlipMarginPts = 1.0;
// The lowest own score a method still reports (see buildParams).
const double kMethodFloor = 20.0;

cv::Mat toGray(const cv::Mat& image)
{
    if (image.empty()) return cv::Mat();
    cv::Mat g;
    if (image.channels() == 1) g = image;
    else if (image.channels() == 4) cv::cvtColor(image, g, cv::COLOR_BGRA2GRAY);
    else cv::cvtColor(image, g, cv::COLOR_BGR2GRAY);
    if (g.depth() != CV_8U) { cv::Mat t; g.convertTo(t, CV_8U); g = t; }
    return g;
}

std::string fmt(double v, int decimals)
{
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(decimals);
    os << v;
    return os.str();
}

// vizbot buildParams(), unchanged in effect.
FixtureLocator::Params buildParams(const Settings& s, const cv::Size& frame)
{
    FixtureLocator::Params p;   // donor defaults for everything not exposed
    // Hold the detect WIDTH the donor tuned for; only raised, only for a frame
    // narrower than the donor's.
    if (frame.width > 0 && frame.width < kDonorFrameWidth)
        p.akaze_detect_scale = std::min(1.0, p.akaze_detect_scale * kDonorFrameWidth / frame.width);
    // Each method reports its best match down to a low floor; locate() then
    // applies Min score -- or accepts a lower score when the pose check
    // clearly confirms the part (each method scores on its own scale; PATCH
    // gives 30-40 on a good board where AKAZE gives 90).
    p.contour_min_match_score  = std::min(s.minMatchScore, kMethodFloor);
    p.patch_min_match_score    = std::min(s.minMatchScore, kMethodFloor);
    p.gradient_min_match_score = std::min(s.minMatchScore, kMethodFloor);

    p.contour_angle_search_range_deg  = s.angleRangeDeg;
    p.patch_angle_search_range_deg    = s.angleRangeDeg;
    p.gradient_angle_search_range_deg = s.angleRangeDeg;

    // 0 = auto Otsu, -N = dark part, +N = bright part; +/-1 still mean auto.
    p.contour_threshold_val = (std::abs(s.thresholdVal) <= 1) ? 0 : s.thresholdVal;
    p.contour_morph_close_kernel_size = s.morphKernel;

    // Plain assignment: an unticked box really means "never runs".
    // Both fallbacks are always available to locateWith(); which methods run,
    // and in what order, is decided by methodOrder() (the Teach self test's
    // plan, or the classic order honouring the two ticks).
    p.gradient_use_fallback = true;
    p.patch_use_fallback    = true;
    p.contour_allow_symmetric = s.contourSymmetric;
    return p;
}

// Identity of a LEARNED model. searchMarginPct is deliberately absent: it
// only affects where locate() hunts, never what learn() builds.
std::string signatureOf(const Settings& s)
{
    std::ostringstream os;
    os << s.minMatchScore << ':' << s.angleRangeDeg << ':' << s.thresholdVal << ':'
       << s.morphKernel << ':' << (s.useGradient ? 1 : 0) << ':' << (s.usePatch ? 1 : 0);
    // Only when ticked, so every existing fixture keeps its signature.
    if (s.contourSymmetric) os << ":sym";
    return os.str();
}

// The signed Threshold reproducing CONTOUR's automatic cut on the teach ROI.
int suggestedThreshold(const cv::Mat& gray, const cv::Rect& roi)
{
    const cv::Rect r = roi & cv::Rect(0, 0, gray.cols, gray.rows);
    if (r.width < 4 || r.height < 4) return 0;
    cv::Mat bin;
    const int cut = std::max(2, (int)std::lround(
        cv::threshold(gray(r), bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU)));
    const int t = std::min(5, std::max(1, std::min(bin.rows, bin.cols) / 100));
    const double white =
        cv::countNonZero(bin.rowRange(0, t)) + cv::countNonZero(bin.rowRange(bin.rows - t, bin.rows)) +
        cv::countNonZero(bin.colRange(0, t)) + cv::countNonZero(bin.colRange(bin.cols - t, bin.cols));
    return white / (2.0 * t * (bin.rows + bin.cols)) > 0.5 ? -cut : cut;
}

// Why a locate failed, in the operator's terms (vizbot diagnose()).
std::string diagnose(const FixtureLocator& loc, const Settings& s, const cv::Rect& search, bool classicOrder = true)
{
    const int kps = loc.debugRefKeypointCount();
    const cv::Rect r = loc.debugRefRoi();
    std::vector<std::string> why;
    if (kps == 0)
        why.push_back("NO keypoints found in the " + std::to_string(r.width) + "x" +
                      std::to_string(r.height) + " ROI - it is too small or too plain for "
                      "AKAZE. Draw a larger ROI over more visible detail (edges, holes, "
                      "printing); search margin and threshold cannot fix this");
    else if (kps < 8)
        why.push_back("only " + std::to_string(kps) + " keypoints in the " +
                      std::to_string(r.width) + "x" + std::to_string(r.height) +
                      " ROI (need 8+); enlarge it or pick an area with more texture/detail");
    if (loc.debugRefContourEmpty())
        why.push_back("no usable contour");
    else if (loc.debugRefContourSymmetric() && !s.contourSymmetric)
        why.push_back("contour is rotationally symmetric, so CONTOUR is disabled - for a round part "
                      "(ring, disc) tick \"Symmetric part: CONTOUR finds position only\"");
    if (classicOrder && !s.useGradient && !s.usePatch)
        why.push_back("GRADIENT and PATCH fallbacks are both off - try enabling one");
    if (search.area() > 0 && r.area() > 0) {
        const double ratio = (double)search.area() / (double)r.area();
        if (ratio > 8.0 && kps < 60)
            why.push_back("the search window is " + fmt(ratio, 0) + "x the ROI area with only " +
                          std::to_string(kps) + " reference keypoints - too many competing "
                          "matches. Draw the fixture ROI round the WHOLE part, or lower the "
                          "search margin %");
    }
    if (why.empty())
        why.push_back(std::to_string(kps) + " keypoints matched too few times");
    std::string out;
    for (size_t i = 0; i < why.size(); ++i) out += (i ? "; " : "") + why[i];
    return out;
}

cv::Rect effectiveSearch(const cv::Rect& roi, const Settings& s, const cv::Size& frame)
{
    cv::Rect search = searchWindow(roi, s, frame);
    if (search.width < 8 || search.height < 8)
        search = cv::Rect(0, 0, frame.width, frame.height);
    return search;
}

// Build (or reuse) the locator for the current settings. False with `why`
// set when the model cannot be learned.
bool ensureLocator(Model& m, const Settings& s, std::string& why)
{
    const std::string sig = signatureOf(s);
    if (m.locator && m.signature == sig && m.builtRoi == m.roi)
        return true;
    auto fresh = std::make_shared<FixtureLocator>(buildParams(s, m.reference.size()));
    if (!fresh->learn(m.reference, m.roi)) {
        m.locator.reset();
        why = "Fixture learn failed: no usable features in the fixture ROI";
        return false;
    }
    m.locator = fresh;
    m.signature = sig;
    m.builtRoi = m.roi;
    return true;
}

void drawRotated(cv::Mat& overlay, const cv::RotatedRect& rr, const cv::Scalar& colour, int thick = 2)
{
    if (overlay.empty()) return;
    cv::Point2f pts[4];
    rr.points(pts);
    for (int i = 0; i < 4; ++i)
        cv::line(overlay, pts[i], pts[(i + 1) % 4], colour, thick, cv::LINE_AA);
}

cv::RotatedRect asRotated(const cv::Rect& r)
{
    return cv::RotatedRect(cv::Point2f(r.x + r.width / 2.f, r.y + r.height / 2.f),
                           cv::Size2f((float)r.width, (float)r.height), 0.f);
}


// ---------------------------------------------------------------------------
// Pose check: the located part, straightened back to the teach position, must
// look like the taught part -- and more like it than the same spot turned by
// any other angle. Edge pictures (gradient magnitude) at ~128 px, compared by
// correlation inside the ellipse inscribed in the box, so lighting changes and
// whatever sits outside the part matter little.
// ---------------------------------------------------------------------------
const int    kCheckSide   = 128;   // longer side of the compared pictures, px
const double kCheckFloor  = 15.0;  // below this the pose matches nothing like the taught part
const double kCheckMargin = 3.0;   // another angle beating the pose by more than this = wrong angle
const int    kCheckStep   = 20;    // other angles tried, degrees apart
// A pose that beats every other angle by this factor is accepted at once.
// Below it (a part whose outline looks alike at several angles, faint marks)
// the remaining methods are tried too and the clearest winner is used.
const double kDecisiveRatio = 1.8;

double checkScale(const cv::Rect& roi) { return kCheckSide / (double)std::max(roi.width, roi.height); }
cv::Size checkSize(const cv::Rect& roi)
{
    const double f = checkScale(roi);
    return cv::Size(std::max(8, (int)std::lround(roi.width * f)), std::max(8, (int)std::lround(roi.height * f)));
}

cv::Mat edgePicture(const cv::Mat& g8)
{
    cv::Mat f, dx, dy, mag;
    g8.convertTo(f, CV_32F);
    cv::GaussianBlur(f, f, cv::Size(3, 3), 0);
    cv::Sobel(f, dx, CV_32F, 1, 0, 3);
    cv::Sobel(f, dy, CV_32F, 0, 1, 3);
    cv::magnitude(dx, dy, mag);
    return mag;
}

cv::Mat checkMask(const cv::Size& sz)
{
    cv::Mat m(sz, CV_8U, cv::Scalar(0));
    cv::ellipse(m, cv::Point(sz.width / 2, sz.height / 2), cv::Size(std::max(1, sz.width / 2 - 3), std::max(1, sz.height / 2 - 3)),
                0, 0, 360, cv::Scalar(255), cv::FILLED);
    return m;
}

double maskedCorrelation(const cv::Mat& a, const cv::Mat& b, const cv::Mat& mask)
{
    cv::Scalar ma, sa, mb, sb;
    cv::meanStdDev(a, ma, sa, mask);
    cv::meanStdDev(b, mb, sb, mask);
    if (sa[0] < 1e-6 || sb[0] < 1e-6) return 0.0;
    cv::Mat da, db;
    cv::subtract(a, ma, da);
    cv::subtract(b, mb, db);
    return cv::mean(da.mul(db), mask)[0] / (sa[0] * sb[0]);
}

// A shrunken copy of the part of `gray` that `M` (base -> image) can sample
// for this ROI, and the matrix that maps base -> that copy.
struct CheckSource { cv::Mat small; cv::Matx33d baseToSmall; };
CheckSource checkSource(const cv::Mat& gray, const cv::Rect& roi, const cv::Mat& M)
{
    CheckSource cs;
    const double f = checkScale(roi);
    cv::Matx33d m(M.at<double>(0, 0), M.at<double>(0, 1), M.at<double>(0, 2),
                  M.at<double>(1, 0), M.at<double>(1, 1), M.at<double>(1, 2), 0, 0, 1);
    const cv::Point2d c(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0);
    const cv::Point2d mc(m(0, 0) * c.x + m(0, 1) * c.y + m(0, 2), m(1, 0) * c.x + m(1, 1) * c.y + m(1, 2));
    const double scale = std::sqrt(std::abs(m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0)));
    const double r = 0.5 * std::hypot(roi.width, roi.height) * std::max(0.1, scale) + 6.0;
    cv::Rect crop((int)std::floor(mc.x - r), (int)std::floor(mc.y - r), (int)std::ceil(2 * r), (int)std::ceil(2 * r));
    crop &= cv::Rect(0, 0, gray.cols, gray.rows);
    if (crop.width < 4 || crop.height < 4) return cs;
    cv::resize(gray(crop), cs.small, cv::Size(), f, f, cv::INTER_AREA);
    const cv::Matx33d toSmall(f, 0, -crop.x * f, 0, f, -crop.y * f, 0, 0, 1);
    cs.baseToSmall = toSmall * m;
    return cs;
}

// The ROI as `cs` shows it, turned by an extra `deltaDeg` about its centre
// (and sized by an extra `scaleMul`).
cv::Mat checkSample(const CheckSource& cs, const cv::Rect& roi, double deltaDeg, double scaleMul = 1.0)
{
    const double f = checkScale(roi) / scaleMul;
    const cv::Size out = checkSize(roi);
    const double a = deltaDeg * CV_PI / 180.0, ca = std::cos(a), sa = std::sin(a);
    const cv::Point2d c(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0), oc(out.width / 2.0, out.height / 2.0);
    // output pixel -> base: c + R * (p - oc) / f
    cv::Matx33d A(ca / f, -sa / f, 0, sa / f, ca / f, 0, 0, 0, 1);
    A(0, 2) = c.x - (A(0, 0) * oc.x + A(0, 1) * oc.y);
    A(1, 2) = c.y - (A(1, 0) * oc.x + A(1, 1) * oc.y);
    const cv::Matx33d D = cs.baseToSmall * A;
    const cv::Mat d = (cv::Mat_<double>(2, 3) << D(0, 0), D(0, 1), D(0, 2), D(1, 0), D(1, 1), D(1, 2));
    cv::Mat dst;
    cv::warpAffine(cs.small, dst, d, out, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);
    return dst;
}

const cv::Mat& checkReference(Model& model)
{
    if (model.verifyRef.empty() || model.verifyRoi != model.roi) {
        const cv::Mat I = (cv::Mat_<double>(2, 3) << 1, 0, 0, 0, 1, 0);
        const CheckSource cs = checkSource(model.reference, model.roi, I);
        model.verifyRef = cs.small.empty() ? cv::Mat() : edgePicture(checkSample(cs, model.roi, 0.0));
        model.verifyRoi = model.roi;
    }
    return model.verifyRef;
}

// ---------------------------------------------------------------------------
// Method order
// ---------------------------------------------------------------------------
const char* const kAllMethods[] = {"AKAZE", "CONTOUR", "PATCH", "GRADIENT"};   // self test order: fastest first

std::vector<std::string> methodOrder(const Settings& s, const Model& m)
{
    if (!s.method.empty() && s.method != "AUTO") return {s.method};
    if (!m.plan.empty()) return m.plan;
    std::vector<std::string> o{"AKAZE"};
    if (s.useGradient) o.push_back("GRADIENT");
    o.push_back("CONTOUR");
    if (s.usePatch) o.push_back("PATCH");
    return o;
}

std::string joinPlan(const std::vector<std::string>& plan)
{
    std::string out;
    for (std::size_t i = 0; i < plan.size(); ++i) out += (i ? (i + 1 == plan.size() ? ", then " : ", ") : "") + plan[i];
    return out;
}

// ---------------------------------------------------------------------------
// Teach self test
// ---------------------------------------------------------------------------
std::vector<MethodCheck> selfTest(const cv::Mat& gray, const cv::Rect& roi, const Settings& s,
                                  const FixtureLocator& loc, const cv::Rect& search)
{
    const int kTrials = 8;
    const cv::Point2f c(roi.x + roi.width / 2.f, roi.y + roi.height / 2.f);
    const double range = std::min(179.0, std::max(0.0, s.angleRangeDeg));
    // Room the part has to move inside the search window, kept modest.
    const double roomX = std::max(0, std::min(roi.x - search.x, search.br().x - roi.br().x));
    const double roomY = std::max(0, std::min(roi.y - search.y, search.br().y - roi.br().y));
    const double ampX = std::min(0.10 * roi.width, 0.5 * roomX), ampY = std::min(0.10 * roi.height, 0.5 * roomY);

    struct Trial { cv::Mat image; cv::Mat truth; };
    std::vector<Trial> trials;
    cv::RNG rng(12345);
    for (int i = 0; i < kTrials; ++i) {
        const double a = range >= 170.0 ? -157.5 + 45.0 * i                    // whole turn, 45 deg apart
                                        : -range + 2.0 * range * (i + 0.5) / kTrials;
        cv::Mat M = cv::getRotationMatrix2D(c, a, 1.0);
        M.at<double>(0, 2) += ampX * std::cos(2.4 * i);
        M.at<double>(1, 2) += ampY * std::sin(2.4 * i + 1.0);
        Trial t;
        cv::warpAffine(gray, t.image, M, gray.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        t.image.convertTo(t.image, CV_8U, (i % 2) ? 0.85 : 1.12, (i % 3 == 0) ? 12.0 : -8.0);
        cv::Mat noise(t.image.size(), CV_16S);
        rng.fill(noise, cv::RNG::NORMAL, 0, 3);
        cv::Mat t16; t.image.convertTo(t16, CV_16S); t16 += noise; t16.convertTo(t.image, CV_8U);
        t.truth = M;
        trials.push_back(t);
    }

    const double tol = std::max(6.0, 0.03 * std::max(roi.width, roi.height));
    const std::vector<cv::Point2f> corners{{(float)roi.x, (float)roi.y}, {(float)roi.br().x, (float)roi.y},
                                           {(float)roi.br().x, (float)roi.br().y}, {(float)roi.x, (float)roi.br().y}};
    auto apply = [](const cv::Mat& M, const cv::Point2f& p) {
        return cv::Point2d(M.at<double>(0, 0) * p.x + M.at<double>(0, 1) * p.y + M.at<double>(0, 2),
                           M.at<double>(1, 0) * p.x + M.at<double>(1, 1) * p.y + M.at<double>(1, 2));
    };

    std::vector<MethodCheck> out;
    int reliable = 0;
    for (const char* name : kAllMethods) {
        MethodCheck mc;
        mc.method = name;
        const bool slow = mc.method == "PATCH" || mc.method == "GRADIENT";
        if (slow && reliable >= 2) { mc.note = "not needed"; out.push_back(mc); continue; }
        if (mc.method == "CONTOUR" && loc.contourDisabledAsSymmetric()) {
            mc.note = "off: the outline looks the same at several angles"; out.push_back(mc); continue;
        }
        mc.tested = true;
        const bool positionOnly = mc.method == "CONTOUR" && s.contourSymmetric;
        double totalMs = 0.0;
        for (const Trial& t : trials) {
            const auto t0 = std::chrono::steady_clock::now();
            const FixtureTransform r = loc.locateWith(mc.method, t.image, search);
            totalMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++mc.trials;
            if (!r.found || r.matrix.empty()) ++mc.missed;
            else {
                double err = 0.0;
                if (positionOnly) err = cv::norm(apply(r.matrix, c) - apply(t.truth, c));
                else for (const auto& p : corners) err = std::max(err, cv::norm(apply(r.matrix, p) - apply(t.truth, p)));
                if (err <= tol) ++mc.correct; else ++mc.wrong;
            }
            if (mc.wrong >= 2 || mc.missed >= 4) break;   // already out
        }
        mc.avgMs = mc.trials ? totalMs / mc.trials : 0.0;
        if (positionOnly) mc.note = "position only";
        if (mc.reliable()) ++reliable;
        out.push_back(mc);
    }
    return out;
}

std::vector<std::string> planFrom(const std::vector<MethodCheck>& checks)
{
    // The self test only ORDERS the methods; none is dropped. Turning the teach
    // image is a harsher test than a part that only shifts (and gentler than
    // real lighting changes), so a method that failed it may still be the one
    // that works on real images -- and every answer is checked anyway.
    // Order: reliable ones fastest first; then by how often they were right
    // (wrong answers count double against); never-right ones last.
    // Empty when nothing found the part even once: Auto then keeps the
    // classic order.
    bool anyRight = false;
    std::vector<const MethodCheck*> all;
    for (const auto& c : checks) {
        if (c.method == "CONTOUR" && !c.tested && c.note.rfind("off", 0) == 0) continue;   // symmetric outline: refuses to run
        all.push_back(&c);
        if (c.correct > 0 || (!c.tested && c.note == "not needed")) anyRight = true;
    }
    if (!anyRight) return {};
    auto rank = [](const MethodCheck* c) {
        if (c->reliable()) return 0;
        if (!c->tested) return 1;                          // skipped as not needed
        return c->correct > 0 ? 2 : 3;
    };
    auto quality = [](const MethodCheck* c) {
        return c->trials ? (c->correct - 2.0 * c->wrong) / c->trials : 0.0;
    };
    std::stable_sort(all.begin(), all.end(), [&](const MethodCheck* a, const MethodCheck* b) {
        if (rank(a) != rank(b)) return rank(a) < rank(b);
        if (rank(a) == 0) return a->avgMs < b->avgMs;
        if (rank(a) == 2 && quality(a) != quality(b)) return quality(a) > quality(b);
        return a->avgMs < b->avgMs;
    });
    std::vector<std::string> plan;
    for (auto* c : all) plan.push_back(c->method);
    return plan;
}

std::string checkLine(const MethodCheck& c)
{
    if (!c.tested) return c.method + " " + c.note;
    std::string s = c.method + " " + std::to_string(c.correct) + "/" + std::to_string(c.trials) + " right";
    if (c.wrong) s += ", " + std::to_string(c.wrong) + " WRONG angle/position";
    if (c.missed) s += ", " + std::to_string(c.missed) + " missed";
    s += " (" + fmt(c.avgMs, 0) + " ms)";
    if (!c.note.empty()) s += " [" + c.note + "]";
    return s;
}

} // namespace

cv::Rect searchWindow(const cv::Rect& rt, const Settings& s, const cv::Size& frame)
{
    if (s.searchMarginPct >= kWholeImageMarginPct)
        return cv::Rect(0, 0, frame.width, frame.height);
    const int marginX = std::max(kMinSearchPadPx, (int)std::lround(rt.width  * s.searchMarginPct / 100.0));
    const int marginY = std::max(kMinSearchPadPx, (int)std::lround(rt.height * s.searchMarginPct / 100.0));
    cv::Rect search = rt;
    search.x -= marginX;
    search.y -= marginY;
    search.width  += 2 * marginX;
    search.height += 2 * marginY;
    search &= cv::Rect(0, 0, frame.width, frame.height);
    if (search.width <= 0 || search.height <= 0)
        search = cv::Rect(0, 0, frame.width, frame.height);
    return search;
}

TeachReport teach(const cv::Mat& image, const cv::Rect& roiIn, const Settings& s, Model& model)
{
    TeachReport rep;
    const cv::Mat gray = toGray(image);
    const cv::Rect roi = roiIn & cv::Rect(0, 0, gray.cols, gray.rows);
    if (gray.empty() || roi.width <= 0 || roi.height <= 0) {
        rep.message = "Fixture teach: empty image or ROI";
        return rep;
    }

    model.clear();
    model.reference = gray.clone();
    model.roi = roi;
    std::string why;
    if (!ensureLocator(model, s, why)) {
        model.clear();
        rep.message = "Fixture teach failed: no usable features in ROI";
        return rep;
    }
    FixtureLocator& locator = *model.locator;
    rep.search = effectiveSearch(roi, s, gray.size());
    rep.keypoints = locator.debugRefKeypointCount();

    // SELF TEST: the teach image turned to known angles and shifted, so the
    // right answer is known. Methods that report a wrong angle are left out of
    // Auto; the reliable ones are tried fastest first.
    rep.checks = selfTest(gray, roi, s, locator, rep.search);
    rep.plan = planFrom(rep.checks);
    model.plan = rep.plan;
    {
        std::string table;
        for (std::size_t k = 0; k < rep.checks.size(); ++k) table += (k ? " | " : "") + checkLine(rep.checks[k]);
        rep.methods = table;
        model.checkSummary = table;
    }

    // SELF CHECK: locate on the very image just learned from, through the same
    // search window Run mode will use, with the methods Run mode will use.
    FixtureTransform check;
    for (const auto& m : methodOrder(s, model)) {
        check = locator.locateWith(m, gray, rep.search);
        if (check.found) break;
    }
    rep.located = check.found;
    rep.method = check.method_used;

    if (!check.found) {
        rep.message = "Fixture NOT re-findable: " + diagnose(locator, s, rep.search);
        if (std::abs(s.thresholdVal) <= 1) {
            const int cut = suggestedThreshold(gray, roi);
            if (cut != 0)
                rep.message += "; for a plain part set Threshold to " + std::to_string(cut) +
                               " (this teach image's automatic cut; " +
                               (cut < 0 ? "negative = part darker than its background"
                                        : "positive = part brighter than its background") +
                               ") so every image uses it";
        }
        std::cout << "[FIXTURE] TEACH SELF CHECK FAILED -- " << rep.message << "\n";
    } else if (check.confidence < s.minMatchScore) {
        rep.score = check.confidence;
        rep.suggestedMin = std::floor(check.confidence * 0.6);
        rep.message = "Fixture LOCATED but scored " + fmt(check.confidence, 1) +
                      " on its own teach image, under the minimum " + fmt(s.minMatchScore, 0) +
                      ". Position is fine - set the minimum to about " + fmt(rep.suggestedMin, 0) +
                      ". (A wider search margin always lowers this score.)";
    } else {
        rep.ok = true;
        rep.score = check.confidence;
        rep.suggestedMin = std::floor(check.confidence * 0.6);
        rep.message = "Fixture taught: " + check.method_used + " " + fmt(rep.score, 1) + "%" +
                      (check.method_used == "AKAZE" ? ", " + std::to_string(rep.keypoints) + " keypoints" : std::string()) +
                      " (suggested Min score " + fmt(rep.suggestedMin, 0) + ")";
        if (check.method_used == "AKAZE" && rep.keypoints > 0 && rep.keypoints < 40)
            rep.message += " - only a few keypoints: draw the ROI over the WHOLE part for a reliable match";
    }

    // The verdict an operator needs first.
    std::string verdict;
    const bool forced = !s.method.empty() && s.method != "AUTO";
    const bool anyReliable = std::any_of(rep.checks.begin(), rep.checks.end(), [](const MethodCheck& c) { return c.reliable(); });
    const std::string turned = s.angleRangeDeg >= 170 ? " through a full circle" : " within the angle range";
    if (rep.plan.empty())
        verdict = "\nSELF TEST: no method found the part when the teach image was turned" + turned +
                  ". Draw the box round more of the part, narrow the Angle range to what the process needs, "
                  "or - for a part that looks the same at every angle (washer, ring) - tick Symmetric part.";
    else if (anyReliable)
        verdict = "\nSELF TEST: works at all tested angles. Auto tries " + joinPlan(rep.plan) +
                  " in that order; every result is checked against the taught picture before it is used.";
    else
        verdict = "\nSELF TEST: no method was right at every angle when the teach image was turned" + turned +
                  ". Auto still tries " + joinPlan(rep.plan) + " in that order and checks every result. "
                  "If the part only shifts in the real process, set Angle range to what it needs (e.g. 10) and teach again; "
                  "for a part that looks the same at every angle (washer, ring) tick Symmetric part.";
    if (forced)
        verdict += " (Method is set to " + s.method + " only.)";
    rep.message += verdict + "\nEach method on the teach image turned to 8 angles: " + rep.methods +
                   ".\nConfirm with Test on folder.";

    std::cout << "[FIXTURE] taught roi=" << roi << " search=" << rep.search
              << " keypoints=" << rep.keypoints
              << " symmetric=" << locator.debugRefContourSymmetric()
              << " plan=" << joinPlan(rep.plan) << " | " << rep.methods << "\n";
    return rep;
}

PoseCheck checkPose(const cv::Mat& image, Model& model, const FixtureTransform& t)
{
    PoseCheck pc;
    if (!t.found || t.matrix.empty() || !model.taught()) return pc;
    const cv::Mat& ref = checkReference(model);
    const cv::Mat gray = toGray(image);
    if (ref.empty() || gray.empty()) return pc;
    cv::Mat M;
    t.matrix.convertTo(M, CV_64F);
    const CheckSource cs = checkSource(gray, model.roi, M);
    if (cs.small.empty()) return pc;
    const cv::Mat mask = checkMask(ref.size());
    pc.score = 100.0 * maskedCorrelation(edgePicture(checkSample(cs, model.roi, 0.0)), ref, mask);
    pc.bestOther = -100.0;
    for (int d = kCheckStep; d < 360; d += kCheckStep) {
        const double v = 100.0 * maskedCorrelation(edgePicture(checkSample(cs, model.roi, d)), ref, mask);
        if (v > pc.bestOther) { pc.bestOther = v; pc.bestOtherAngle = d > 180 ? d - 360 : d; }
    }
    // Rejected only when another angle is CLEARLY better; one that is merely
    // about as good (a round hole, a hex outline) leaves the answer unclear,
    // not wrong -- see `decisive`.
    pc.ok = pc.score >= kCheckFloor && pc.bestOther <= pc.score + std::max(kCheckMargin, 0.25 * pc.score);
    pc.decisive = pc.ok && pc.score >= kDecisiveRatio * std::max(pc.bestOther, 10.0);
    // A few degrees out: a slightly turned copy fits clearly better (a method
    // that is 9 deg off still beats every far angle, so the loop above alone
    // would let it through). The allowance grows with the score, so a pose
    // that is merely not perfect is not thrown away.
    // The same for the size: a pose 20 % too big or small fits a resized copy
    // clearly better.
    const struct { double deg, scale; } near[] = {{-15, 1}, {-8, 1}, {8, 1}, {15, 1}, {0, 0.85}, {0, 1.18}};
    for (const auto& n : near) {
        if (!pc.ok) break;
        const double v = 100.0 * maskedCorrelation(edgePicture(checkSample(cs, model.roi, n.deg, n.scale)), ref, mask);
        if (v > pc.score + std::max(kCheckMargin, 0.25 * pc.score)) {
            pc.ok = pc.decisive = false; pc.bestOther = v; pc.bestOtherAngle = n.deg; pc.bestOtherScale = n.scale;
        }
    }
    return pc;
}

cv::Mat straighten(const cv::Mat& image, const cv::Rect& roi, const FixtureTransform& t)
{
    if (image.empty() || roi.area() <= 0) return cv::Mat();
    cv::Mat bgr;
    if (image.channels() == 1) cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4) cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    else bgr = image;
    if (!t.found || t.matrix.empty()) {
        const cv::Rect r = roi & cv::Rect(0, 0, bgr.cols, bgr.rows);
        return r.area() > 0 ? bgr(r).clone() : cv::Mat();
    }
    cv::Mat M;
    t.matrix.convertTo(M, CV_64F);
    M = M.clone();
    // output (x, y) = base (roi.x + x, roi.y + y)
    M.at<double>(0, 2) += M.at<double>(0, 0) * roi.x + M.at<double>(0, 1) * roi.y;
    M.at<double>(1, 2) += M.at<double>(1, 0) * roi.x + M.at<double>(1, 1) * roi.y;
    cv::Mat out;
    cv::warpAffine(bgr, out, M, roi.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT, cv::Scalar(40, 40, 40));
    return out;
}

LocateResult locate(const cv::Mat& image, const Settings& s, Model& model, const OrientationJudge& judge)
{
    LocateResult res;
    const auto tStart = std::chrono::steady_clock::now();
    if (!model.taught()) { res.message = "Fixture not taught"; return res; }
    const cv::Mat gray = toGray(image);
    if (gray.empty()) { res.message = "Fixture: empty image"; return res; }

    // Both the taught ROI and the reference are in teach-time pixels; a
    // rescaled image would locate to a confident, wrong position.
    if (model.reference.size() != gray.size()) {
        res.message = "Fixture resolution mismatch: reference is " +
                      std::to_string(model.reference.cols) + "x" + std::to_string(model.reference.rows) +
                      " but the image is " + std::to_string(gray.cols) + "x" + std::to_string(gray.rows) +
                      " - re-teach after a resolution change";
        return res;
    }

    std::string why;
    if (!ensureLocator(model, s, why)) { res.message = why; return res; }
    FixtureLocator& locator = *model.locator;
    res.search = effectiveSearch(model.roi, s, gray.size());

    // Each method in turn; a result is used only when it clears Min score AND
    // the pose check (the straightened part looks like the taught part, better
    // than at any other angle). A method that confidently reports a wrong
    // angle -- CONTOUR on a hex head, say -- is skipped, not trusted.
    FixtureTransform t, lowScore;
    FixtureTransform candidate; double candidateLead = -1e9, candidateScore = -1.0;
    for (const auto& m : methodOrder(s, model)) {
        const FixtureTransform r = locator.locateWith(m, gray, res.search);
        auto note = [&](const std::string& n) { res.tried += (res.tried.empty() ? "" : "; ") + m + ": " + n; };
        if (!r.found) { note("not found"); continue; }
        const bool positionOnly = m == "CONTOUR" && s.contourSymmetric;
        const bool underMin = r.confidence < s.minMatchScore;
        if (underMin && positionOnly) {
            note(fmt(r.confidence, 1) + "% under Min score");
            if (!lowScore.found) lowScore = r;
            if (r.confidence > res.underMinScore) {
                res.underMinScore = r.confidence; res.underMinMethod = m; res.underMinLooksRight = true;
            }
            continue;
        }
        if (!positionOnly) {
            const PoseCheck pc = checkPose(gray, model, r);
            if (underMin && !(pc.ok && pc.decisive)) {
                note(fmt(r.confidence, 1) + "% under Min score, and the check does not clearly confirm it (check " +
                     fmt(pc.score, 0) + " vs " + fmt(pc.bestOther, 0) + ")");
                if (!lowScore.found) lowScore = r;
                if (r.confidence > res.underMinScore) {
                    res.underMinScore = r.confidence; res.underMinMethod = m; res.underMinLooksRight = pc.ok;
                }
                continue;
            }
            if (underMin) note(fmt(r.confidence, 1) + "% under Min score, accepted: the check clearly confirms it (check " +
                               fmt(pc.score, 0) + " vs " + fmt(pc.bestOther, 0) + ")");
            if (!pc.ok) {
                note(pc.score < kCheckFloor
                         ? "rejected, does not look like the taught part (check " + fmt(pc.score, 0) + ")"
                         : pc.bestOtherScale != 1.0
                               ? "rejected, wrong size (check " + fmt(pc.score, 0) + ", " + fmt(pc.bestOther, 0) +
                                     " at x" + fmt(pc.bestOtherScale, 2) + ")"
                               : "rejected, wrong angle (check " + fmt(pc.score, 0) + ", " + fmt(pc.bestOther, 0) +
                                     " when turned " + fmt(pc.bestOtherAngle, 0) + " deg)");
                std::cout << "[FIXTURE] " << m << " rejected by pose check: score=" << pc.score
                          << " bestOther=" << pc.bestOther << " at " << pc.bestOtherAngle << "\n";
                continue;
            }
            if (!pc.decisive) {
                // Matches, but not clearly better than other angles: keep it and
                // see whether a later method gives a clearer answer.
                note("not clear-cut (check " + fmt(pc.score, 0) + " vs " + fmt(pc.bestOther, 0) + ")");
                if (pc.score - pc.bestOther > candidateLead) {
                    candidate = r; candidateLead = pc.score - pc.bestOther; candidateScore = pc.score;
                }
                continue;
            }
            res.checkScore = pc.score;
        }
        t = r;
        break;
    }
    if (!t.found && candidate.found) {
        t = candidate;
        res.checkScore = candidateScore;
        res.tried += "; used " + candidate.method_used + " (clearest)";
        res.angleUnclear = true;
    }

    // The standalone's resolveOrientationAmbiguity(): a consumer bound to the
    // fixture scores the found pose and its 180-degree twin; the twin wins only
    // by the 1-point margin. Then the CONTOUR sanity floor.
    std::string rejected;
    const FixtureTransform flipped = t.found ? locator.flipTransform180(t) : FixtureTransform();
    if (judge && flipped.found) {
        const Orientation atFound = judge(t);
        if (atFound.available) {
            const Orientation atFlip = judge(flipped);
            const bool willFlip = atFlip.available && atFlip.found &&
                                  atFlip.score > atFound.score + kFlipMarginPts;
            std::cout << "[ORIENTATION_RESOLVE] angle=" << t.angle_deg
                      << " scoreAtOriginal=" << atFound.score
                      << " scoreAtFlipped=" << atFlip.score
                      << " gap=" << (atFlip.score - atFound.score)
                      << " willFlip=" << willFlip
                      << " judge=" << atFound.judge << "\n";
            const Orientation kept = willFlip ? atFlip : atFound;
            if (willFlip) t = flipped;
            const double floor = std::max(25.0, kept.okMin * 0.5);
            if (kept.found && kept.score < floor && t.method_used.rfind("CONTOUR", 0) == 0) {
                rejected = "Fixture rejected: " + t.method_used + " found a shape, but \"" + kept.judge +
                           "\" scored only " + fmt(kept.score, 1) + "% on it at either orientation (floor " +
                           fmt(floor, 0) + ") - not the taught part";
                std::cout << "[FIXTURE] " << rejected << "\n";
                t.found = false;
            }
        }
    }

    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
    res.t = t;
    res.score = t.found ? t.confidence : 0.0;
    const std::string triedNote = res.tried.empty() ? std::string() : "  [" + res.tried + "]";
    if (!t.found) {
        res.found = false;
        if (!rejected.empty()) res.message = rejected;
        else if (lowScore.found && res.tried.find("rejected") == std::string::npos)
            res.message = "Fixture located but scored " + fmt(lowScore.confidence, 1) +
                          ", under the minimum " + fmt(s.minMatchScore, 0);
        else
            res.message = "Fixture not found: " + diagnose(locator, s, res.search, model.plan.empty() && (s.method.empty() || s.method == "AUTO"));
        res.message += triedNote;
        return res;
    }
    res.found = true;
    res.message = std::string(res.angleUnclear ? "ANGLE UNCLEAR - position found, angle may be wrong. " : "") +
                  "Fixture " + t.method_used + " " + fmt(t.confidence, 1) + "%  ang=" +
                  fmt(t.angle_deg, 2) + "  sc=" + fmt(t.scale, 3) +
                  (res.checkScore >= 0 ? "  check=" + fmt(res.checkScore, 0) : std::string("  (position only)")) + triedNote;
    return res;
}

Preview preview(const cv::Mat& image, const cv::Rect& roiIn, const Settings& s, int maxSide)
{
    Preview pv;
    const cv::Mat gray = toGray(image);
    if (gray.empty()) return pv;
    const cv::Rect roi = roiIn & cv::Rect(0, 0, gray.cols, gray.rows);
    if (roi.width < 8 || roi.height < 8) return pv;
    const cv::Mat crop = gray(roi);
    const double f = std::min(1.0, maxSide / (double)std::max(roi.width, roi.height));
    cv::Mat small;
    cv::resize(crop, small, cv::Size(), f, f, f < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
    const cv::Scalar good(90, 220, 60), warn(0, 170, 255), bad(60, 60, 235);   // BGR

    // ---- Part + AKAZE points (the detector settings learn() uses) ----
    {
        const FixtureLocator::Params p = buildParams(s, gray.size());
        cv::Ptr<cv::AKAZE> akaze = cv::AKAZE::create();
        akaze->setThreshold(p.akaze_threshold);
        akaze->setNOctaves(p.akaze_octaves);
        akaze->setNOctaveLayers(p.akaze_octave_layers);
        const double ds = (p.akaze_detect_scale > 0.0 && p.akaze_detect_scale < 1.0) ? p.akaze_detect_scale : 1.0;
        cv::Mat src = crop;
        if (ds < 1.0) cv::resize(crop, src, cv::Size(), ds, ds, cv::INTER_AREA);
        std::vector<cv::KeyPoint> kps;
        akaze->detect(src, kps);
        pv.keypoints = (int)kps.size();
        cv::cvtColor(small, pv.part, cv::COLOR_GRAY2BGR);
        const double k = f / ds;
        const int r = std::max(3, (int)std::lround(std::min(pv.part.cols, pv.part.rows) / 70.0));
        for (const auto& kp : kps) {
            const cv::Point c((int)std::lround(kp.pt.x * k), (int)std::lround(kp.pt.y * k));
            cv::circle(pv.part, c, r + 1, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
            cv::circle(pv.part, c, r, cv::Scalar(255, 230, 0), 2, cv::LINE_AA);
        }
        if (pv.keypoints < 8) {
            pv.partLevel = 2;
            pv.partHint = std::to_string(pv.keypoints) + " points - too plain for AKAZE. Draw the box round more of the part "
                          "(edges, holes, printing); Auto will lean on PATCH / CONTOUR.";
        } else if (pv.keypoints < 40) {
            pv.partLevel = 1;
            pv.partHint = std::to_string(pv.keypoints) + " points - AKAZE can work, but more detail in the box makes it surer.";
        } else {
            pv.partHint = std::to_string(pv.keypoints) + " points - plenty of detail for AKAZE, the fastest method.";
        }
    }

    // ---- CONTOUR's outline with the current Threshold / Morph kernel ----
    {
        const int thr = (std::abs(s.thresholdVal) <= 1) ? 0 : s.thresholdVal;
        pv.thresholdIsAuto = thr == 0;
        pv.autoThreshold = suggestedThreshold(gray, roi);
        cv::Mat bin = FixtureLocator::contourBinary(crop, thr, s.morphKernel);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bin.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        int best = -1; double bestArea = 0.0;
        for (int i = 0; i < (int)contours.size(); ++i) {
            const double a = std::abs(cv::contourArea(contours[i]));
            if (a > bestArea) { bestArea = a; best = i; }
            if (a > 0.002 * crop.total()) ++pv.outlinePieces;
        }
        pv.outlineAreaPct = 100.0 * bestArea / (double)crop.total();
        // Picture: the part (white in CONTOUR's eyes) tinted blue over the dimmed image.
        cv::Mat binSmall;
        cv::resize(bin, binSmall, small.size(), 0, 0, cv::INTER_NEAREST);
        cv::Mat base;
        cv::cvtColor(small, base, cv::COLOR_GRAY2BGR);
        base *= 0.45;
        cv::Mat tint(base.size(), CV_8UC3, cv::Scalar(235, 150, 40));
        cv::Mat mixed;
        cv::addWeighted(base, 0.45, tint, 0.55, 0, mixed);
        mixed.copyTo(base, binSmall);
        pv.outline = base;
        const int thick = std::max(2, (int)std::lround(std::min(base.cols, base.rows) / 110.0));
        for (int i = 0; i < (int)contours.size(); ++i) {
            if (i == best) continue;
            std::vector<cv::Point> sc;
            for (const auto& p : contours[i]) sc.emplace_back((int)std::lround(p.x * f), (int)std::lround(p.y * f));
            cv::polylines(pv.outline, sc, true, cv::Scalar(0, 140, 255), 1, cv::LINE_AA);
        }
        if (best >= 0) {
            std::vector<cv::Point> sc;
            for (const auto& p : contours[best]) sc.emplace_back((int)std::lround(p.x * f), (int)std::lround(p.y * f));
            cv::polylines(pv.outline, sc, true, cv::Scalar(80, 255, 80), thick, cv::LINE_AA);
            const cv::Moments m = cv::moments(contours[best]);
            if (m.m00 > 1e-6) {
                const cv::Point c((int)std::lround(m.m10 / m.m00 * f), (int)std::lround(m.m01 / m.m00 * f));
                cv::drawMarker(pv.outline, c, cv::Scalar(255, 255, 255), cv::MARKER_CROSS, 6 * thick, thick, cv::LINE_AA);
            }
            const cv::Rect bb = cv::boundingRect(contours[best]);
            const int e = 2;
            pv.outlineSidesTouched = (bb.x <= e) + (bb.y <= e) + (bb.br().x >= crop.cols - e) + (bb.br().y >= crop.rows - e);
        }
        const std::string cut = pv.thresholdIsAuto
            ? (pv.autoThreshold ? " (Auto cut " + std::to_string(std::abs(pv.autoThreshold)) +
                                      (pv.autoThreshold < 0 ? ", part darker)" : ", part brighter)") : std::string(" (Auto)"))
            : " (Threshold " + std::to_string(thr) + ")";
        if (best < 0 || pv.outlineAreaPct < 3.0) {
            pv.outlineLevel = 2;
            pv.outlineHint = "No real outline" + cut + " - CONTOUR has nothing to follow. Try the other polarity "
                             "(Threshold " + std::to_string(-(pv.autoThreshold ? pv.autoThreshold : 128)) + ").";
        } else if (!pv.thresholdIsAuto && pv.autoThreshold != 0 && (thr > 0) != (pv.autoThreshold > 0) &&
                   pv.outlineSidesTouched >= 2) {
            pv.outlineLevel = 2;
            pv.outlineHint = "Threshold " + std::to_string(thr) + " picks the BACKGROUND (blue), not the part: the part here is " +
                             (pv.autoThreshold < 0 ? "darker" : "brighter") + " than its background. Use Threshold " +
                             std::to_string(pv.autoThreshold) + " (or 0 = Auto).";
        } else if (pv.outlineSidesTouched == 4 || pv.outlineAreaPct > 85.0) {
            pv.outlineLevel = 2;
            pv.outlineHint = "The outline fills the box" + cut + " - CONTOUR sees the background, not the part. "
                             "Flip the polarity (Threshold " + std::to_string(-(pv.autoThreshold ? pv.autoThreshold : 128)) +
                             ") or leave some background round the part.";
        } else if (pv.outlineSidesTouched >= 1) {
            pv.outlineLevel = 1;
            pv.outlineHint = "Outline runs into the box edge" + cut + " - the part joins something there (the surface it sits on) "
                             "or the box is too tight. Fine if that edge moves with the part; otherwise leave a margin of background.";
        } else if (pv.outlinePieces > 6) {
            pv.outlineLevel = 1;
            pv.outlineHint = "Outline is broken into " + std::to_string(pv.outlinePieces) + " pieces" + cut +
                             " - a larger Morph kernel joins them.";
        } else {
            pv.outlineHint = "Clean outline, " + std::to_string((int)std::lround(pv.outlineAreaPct)) + "% of the box" + cut +
                             " - good for CONTOUR. (A round or hexagonal outline cannot show the angle on its own; Auto checks that.)";
        }
    }

    // ---- Edges (GRADIENT and the pose check) ----
    {
        cv::Mat e = edgePicture(small);
        double mx = 0.0;
        cv::minMaxLoc(e, nullptr, &mx);
        cv::Mat e8;
        e.convertTo(e8, CV_8U, mx > 0 ? 255.0 / mx : 0.0);
        cv::Mat boosted;
        cv::sqrt(e / std::max(mx, 1e-6), boosted);   // faint edges stay visible
        boosted.convertTo(e8, CV_8U, 255.0);
        cv::applyColorMap(e8, pv.edges, cv::COLORMAP_INFERNO);
        pv.edgeCoverPct = 100.0 * cv::countNonZero(e > 0.15 * mx) / (double)e.total();
        if (pv.edgeCoverPct < 2.0) {
            pv.edgesLevel = 2;
            pv.edgesHint = "Almost no edges - the box is too plain to check the part's angle.";
        } else if (pv.edgeCoverPct < 6.0) {
            pv.edgesLevel = 1;
            pv.edgesHint = "Few edges (" + fmt(pv.edgeCoverPct, 0) + "% of the box) - marks this faint make the angle hard to confirm; "
                           "keep the box tight round them.";
        } else {
            pv.edgesHint = "Edges cover " + fmt(pv.edgeCoverPct, 0) + "% of the box - what GRADIENT matches and every result is checked against.";
        }
    }
    (void)good; (void)warn; (void)bad;
    return pv;
}

void drawTeach(cv::Mat& overlay, const cv::Rect& roi, const TeachReport& r)
{
    if (overlay.empty()) return;
    const cv::Scalar colour = r.ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
    drawRotated(overlay, asRotated(roi), colour);
    cv::rectangle(overlay, r.search, cv::Scalar(255, 160, 0), 1);
    const char* verdict = r.ok ? "OK" : (r.located ? "LOW SCORE" : "NOT FOUND");
    cv::putText(overlay, cv::format("FIXTURE %s  kp=%d  score=%.1f", verdict, r.keypoints, r.score),
                cv::Point(roi.x, std::max(20, roi.y - 8)), cv::FONT_HERSHEY_SIMPLEX, 0.6, colour, 2);
}

void drawLocated(cv::Mat& overlay, const cv::Rect& roi, const LocateResult& r)
{
    if (overlay.empty()) return;
    if (!r.found) {
        drawRotated(overlay, asRotated(roi), cv::Scalar(0, 0, 255));
        cv::putText(overlay, "FIXTURE NOT FOUND", cv::Point(roi.x, std::max(20, roi.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);
        return;
    }
    // Only the box where the part IS, as the standalone draws it.
    const cv::RotatedRect at = FixtureLocator::transformRotatedRect(r.t, asRotated(roi));
    drawRotated(overlay, at, cv::Scalar(0, 255, 0));
    const cv::Rect b = at.boundingRect();
    cv::putText(overlay,
                cv::format("FIXTURE %s %.1f%%  ang=%.2f  sc=%.3f", r.t.method_used.c_str(),
                           r.t.confidence, r.t.angle_deg, r.t.scale),
                cv::Point(std::max(0, b.x), std::max(20, b.y - 8)),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
}

} // namespace sv_fixture

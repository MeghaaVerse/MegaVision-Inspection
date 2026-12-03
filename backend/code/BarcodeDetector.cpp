// barcode_detector.cpp - INTELLIGENT ADAPTIVE DETECTION
//
// PORTED FROM: user-supplied barcode_detector.cpp. The multi-phase scanning
// strategy (Phase 1 quick scan, Phase 2 contrast/adaptive threshold, Phase 3
// region split, Phase 4 upscale) was originally kept unchanged from the
// source project. Phase 3 has since been rewritten (see its own comment,
// below) after a real multi-code test image showed its old fixed left/right
// split couldn't handle a denser grid layout -- confirmed directly, not
// assumed, before changing it. Every other phase is still unchanged from
// the original. Changes made when porting are marked "ADAPTATION" inline
// below; see barcode_detector.h's banner comment for the full list.
#include "BarcodeDetector.h"
#include <iostream>
#include <sstream>
#include <chrono>
#include <set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <QDir>   // directory creation; <filesystem> is missing from g++ 7
#include <thread>
#include <atomic>

using clock_type = std::chrono::high_resolution_clock;

namespace {
// ADAPTATION 4: debug image output directory. Was /tmp — moved to a path
// under the project's own tree on request so debug output survives a
// reboot / doesn't get lost among other /tmp scratch files, and is easy
// to find alongside the rest of this project's test material.
const std::string kDebugImageDir = "/home/qualviz/Music/fixture_test/test2";

// ADAPTATION 3: symbology name -> zbar constant, matching
// CodeDetectionParams::oneDCodeTypes string values exactly
// (models/code_detection_params.h).
zbar::zbar_symbol_type_t zbarTypeForName(const std::string &name)
{
    if (name == "Code39")   return zbar::ZBAR_CODE39;
    if (name == "Code128")  return zbar::ZBAR_CODE128;
    if (name == "Code93")   return zbar::ZBAR_CODE93;
    if (name == "Codabar")  return zbar::ZBAR_CODABAR;
    if (name == "EAN8")     return zbar::ZBAR_EAN8;
    if (name == "EAN13")    return zbar::ZBAR_EAN13;
    if (name == "UPCA")     return zbar::ZBAR_UPCA;
    if (name == "UPCE")     return zbar::ZBAR_UPCE;
    if (name == "ITF25")    return zbar::ZBAR_I25;
    return zbar::ZBAR_NONE;
}

// All symbologies this wrapper knows about — used to enable everything by
// default (original behavior) and to reset before applying a restricted set.
const std::vector<zbar::zbar_symbol_type_t> &allOneDSymbologies()
{
    static const std::vector<zbar::zbar_symbol_type_t> kAll = {
        zbar::ZBAR_CODE39, zbar::ZBAR_CODE128, zbar::ZBAR_CODE93,
        zbar::ZBAR_CODABAR, zbar::ZBAR_EAN8, zbar::ZBAR_EAN13,
        zbar::ZBAR_UPCA, zbar::ZBAR_UPCE, zbar::ZBAR_I25,
        zbar::ZBAR_DATABAR, zbar::ZBAR_DATABAR_EXP, zbar::ZBAR_PDF417
    };
    return kAll;
}
} // namespace

BarcodeDetector::BarcodeDetector()
    : enhance_image_(true),
      multi_detect_(true),
      use_opencv_qr_(true),
      use_multiscale_(true),
      debug_mode_(false),
      initialized_(false) {
}

BarcodeDetector::~BarcodeDetector() {
}

bool BarcodeDetector::initialize() {
    try {
        scanner_.set_config(zbar::ZBAR_NONE, zbar::ZBAR_CFG_ENABLE, 1);

        // Enable all barcode types by default (original behavior preserved).
        // ADAPTATION 3 note: this now includes ZBAR_CODABAR and ZBAR_I25,
        // which the original left disabled — with them on, zbar alone covers
        // every 1D type in the Hikrobot doc's checklist (see architecture
        // doc §3.6 correction: Code93/Codabar/ITF25 all supported by zbar).
        for (auto sym : allOneDSymbologies())
            scanner_.set_config(sym, zbar::ZBAR_CFG_ENABLE, 1);
        scanner_.set_config(zbar::ZBAR_QRCODE, zbar::ZBAR_CFG_ENABLE, 1);

        // Optimize: thorough scanning for better detection
        scanner_.set_config(zbar::ZBAR_NONE, zbar::ZBAR_CFG_X_DENSITY, 1);
        scanner_.set_config(zbar::ZBAR_NONE, zbar::ZBAR_CFG_Y_DENSITY, 1);

        // ADAPTATION 4: debug_mode_ has no UI/config path anywhere in this
        // codebase (confirmed by grep — setDebugMode() was never called
        // from CodeDetectionTool/ZbarDmtxCodeEngine/UI). Added an env-var
        // hook here so debug images (candidate overlay, intermediate
        // masks) can be captured on real hardware without a UI change or
        // a rebuild-just-to-add-a-call-site: run with
        // QUALVIZ_CODE_DEBUG=1 set and check kDebugImageDir afterward
        // (see saveDebugImage()).
        if (std::getenv("QUALVIZ_CODE_DEBUG") != nullptr) {
            debug_mode_ = true;
            std::cout << "BarcodeDetector debug mode ON (QUALVIZ_CODE_DEBUG set) -- "
                       << "images will be saved to " << kDebugImageDir << "/*.png" << std::endl;
        }

        initialized_ = true;
        std::cout << "BarcodeDetector initialized" << std::endl;
        return true;

    } catch (const std::exception& e) {
        std::cerr << "Failed to initialize: " << e.what() << std::endl;
        return false;
    }
}

// ── ADAPTATION 3: new methods, not in the original ─────────────────────────
void BarcodeDetector::setEnabledOneDTypes(const std::vector<std::string>& typeNames) {
    if (!initialized_) return;

    ean13_is_upca_dependency_only_ = false;

    if (typeNames.empty()) {
        // Empty = enable everything (matches original / initialize() default)
        for (auto sym : allOneDSymbologies())
            scanner_.set_config(sym, zbar::ZBAR_CFG_ENABLE, 1);
        return;
    }

    // Disable everything first, then enable only the requested set —
    // mirrors the Hikrobot doc's per-type checkbox list exactly.
    for (auto sym : allOneDSymbologies())
        scanner_.set_config(sym, zbar::ZBAR_CFG_ENABLE, 0);

    bool upcaRequested  = std::find(typeNames.begin(), typeNames.end(), "UPCA")  != typeNames.end();
    bool ean13Requested = std::find(typeNames.begin(), typeNames.end(), "EAN13") != typeNames.end();

    for (const auto &name : typeNames) {
        zbar::zbar_symbol_type_t sym = zbarTypeForName(name);
        if (sym != zbar::ZBAR_NONE)
            scanner_.set_config(sym, zbar::ZBAR_CFG_ENABLE, 1);
    }

    // BUGFIX: UPC-A alone does not decode in zbar unless EAN-13 is also
    // enabled — see the class comment on ean13_is_upca_dependency_only_ in
    // barcode_detector.h for why. Force it on here as a decode dependency,
    // and remember that it wasn't genuinely requested so scanWithZBar() can
    // hide EAN-13-typed results the user never asked for.
    if (upcaRequested && !ean13Requested) {
        scanner_.set_config(zbar::ZBAR_EAN13, zbar::ZBAR_CFG_ENABLE, 1);
        ean13_is_upca_dependency_only_ = true;
    }
}

void BarcodeDetector::setQREnabled(bool enabled) {
    if (!initialized_) return;
    scanner_.set_config(zbar::ZBAR_QRCODE, zbar::ZBAR_CFG_ENABLE, enabled ? 1 : 0);
    use_opencv_qr_ = enabled;   // keep the QRCodeDetector fallback in sync
}

void BarcodeDetector::setPDF417Enabled(bool enabled) {
    if (!initialized_) return;
    scanner_.set_config(zbar::ZBAR_PDF417, zbar::ZBAR_CFG_ENABLE, enabled ? 1 : 0);
    pdf417_enabled_ = enabled;   // see header comment — get_config(PDF417) crashes, track separately
}

void BarcodeDetector::saveDebugImage(const cv::Mat& image, const std::string& suffix) {
    if (debug_mode_ && !image.empty()) {
        // PERF FIX (2026-09-08, requested directly): these were costing
        // 1.1-1.9 SECONDS combined per detect() call on real Pi hardware
        // (measured directly, not estimated -- see the per-save timing
        // this same diagnostic pass added). Two real, fixable causes:
        //   1. cv::imwrite() was using OpenCV's DEFAULT png compression,
        //      which favors small file size over encode speed -- exactly
        //      backwards for a diagnostic image that gets looked at once
        //      and otherwise just sits on disk. Set to the fastest PNG
        //      compression level explicitly.
        //   2. Every debug image was saved at FULL capture resolution
        //      (~11MP on Rohit's real captures). Nothing about visually
        //      checking candidate box placement or threshold quality
        //      needs full resolution -- downscaled to the same 1600px
        //      already validated elsewhere tonight (Phase 1/2's own
        //      downscale, Phase 3 localization's 2400px) preserves full
        //      visual usefulness at a fraction of the encode/write cost,
        //      since both scale roughly with pixel count.
        // Neither of these change WHAT gets decoded or how -- purely
        // debug-image I/O, zero accuracy impact.
        auto t0 = clock_type::now();

        cv::Mat toSave = image;
        const int kDebugImageMaxDim = 1600;
        int longSide = std::max(image.cols, image.rows);
        if (longSide > kDebugImageMaxDim) {
            double scale = static_cast<double>(kDebugImageMaxDim) / longSide;
            cv::resize(image, toSave, cv::Size(), scale, scale, cv::INTER_AREA);
        }

        // Directory created on first use if it doesn't exist yet -- cv::imwrite
        // fails silently (returns false, no exception) when the target
        // directory is missing, which would otherwise look like debug mode
        // just isn't working with no indication why.
        QDir().mkpath(QString::fromStdString(kDebugImageDir));
        std::string filename = kDebugImageDir + "/barcode_debug_" + suffix + ".png";
        std::vector<int> pngParams = {cv::IMWRITE_PNG_COMPRESSION, 1,
                                        cv::IMWRITE_PNG_STRATEGY, cv::IMWRITE_PNG_STRATEGY_RLE};
        bool ok = cv::imwrite(filename, toSave, pngParams);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      clock_type::now() - t0).count();
        if (ok) {
            std::cout << "  Debug saved: " << filename << " (" << ms << "ms)" << std::endl;
        } else {
            std::cerr << "  Debug save FAILED: " << filename
                       << " (check directory exists/writable)" << std::endl;
        }
    }
}

cv::Mat BarcodeDetector::preprocessImage(const cv::Mat& image) {
    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = image.clone();
    }
    return gray;
}

// Core scanning function - returns results from ONE image
std::vector<BarcodeResult> BarcodeDetector::scanWithZBar(const cv::Mat& image, int x_offset, int y_offset) {
    return scanWithZBar(image, x_offset, y_offset, scanner_);
}

// PARALLEL DECODE: same logic as above, but against an EXTERNALLY-owned
// scanner instead of the shared scanner_ member — see this method's
// declaration comment in the header for why that split exists. Every line
// below is identical to the member-based version; only the scanner
// reference changed, so behavior for existing (single-threaded) callers is
// unchanged.
std::vector<BarcodeResult> BarcodeDetector::scanWithZBar(const cv::Mat& image, int x_offset, int y_offset,
                                                            zbar::ImageScanner& scanner) {
    std::vector<BarcodeResult> results;

    if (image.empty()) return results;

    try {
        int width = image.cols;
        int height = image.rows;
        uchar* raw = const_cast<uchar*>(image.data);

        zbar::Image zbar_image(width, height, "Y800", raw, width * height);
        int n = scanner.scan(zbar_image);

        if (n > 0) {
            for (zbar::Image::SymbolIterator symbol = zbar_image.symbol_begin();
                 symbol != zbar_image.symbol_end(); ++symbol) {

                BarcodeResult result;
                result.type = symbol->get_type_name();
                result.data = symbol->get_data();
                result.confidence = 1.0;

                // BUGFIX: see ean13_is_upca_dependency_only_'s comment in
                // barcode_detector.h — if EAN13 was only turned on
                // internally to make UPC-A decode work, don't surface a
                // result the user typed as "EAN-13" (zbar sometimes reports
                // the non-UPC-A-compatible member of a scan as plain
                // EAN-13 even with UPCA enabled, e.g. a 13-digit code that
                // doesn't start with a leading zero).
                if (ean13_is_upca_dependency_only_ && result.type == "EAN-13")
                    continue;

                // Get polygon points and adjust for offset (for region-based scanning)
                int point_count = symbol->get_location_size();
                for (int i = 0; i < point_count; i++) {
                    cv::Point pt(symbol->get_location_x(i) + x_offset,
                                symbol->get_location_y(i) + y_offset);
                    result.polygon.push_back(pt);
                }

                if (!result.polygon.empty()) {
                    result.boundingBox = cv::boundingRect(result.polygon);
                }

                results.push_back(result);
            }
        }

        zbar_image.set_data(nullptr, 0);

    } catch (const std::exception& e) {
        std::cerr << "ZBar scan error: " << e.what() << std::endl;
    }

    return results;
}

// PARALLEL DECODE: configures an EXISTING, caller-owned ImageScanner to
// replicate scanner_'s CURRENT per-symbology enable state. Queried via
// get_config rather than re-deriving from initialize()'s defaults, so it
// correctly reflects whatever setEnabledOneDTypes()/setQREnabled() most
// recently set for THIS run (e.g. if the user only checked Code128, worker
// threads only scan for Code128 too — matching the single-threaded path
// exactly, not silently reverting to "scan everything").
//
// Takes `target` BY REFERENCE and configures it in place, rather than
// constructing and returning a new ImageScanner by value — see this
// method's header declaration comment for the use-after-free that
// returning by value would have caused.
void BarcodeDetector::applyCurrentScannerConfigTo(zbar::ImageScanner& target) {
    // ZBAR_NONE as the symbology argument means "all symbologies" for
    // set_config, but get_config needs each symbology queried individually
    // — there's no "get all" wildcard on the read side.
    //
    // BUGFIX (2026-09-08, crash confirmed via backtrace, isolated in a
    // standalone repro, not guessed): get_config(ZBAR_PDF417, ...)
    // segfaults inside libzbar itself in this build — every other
    // symbology's get_config succeeds. PDF417 is applied separately below
    // from pdf417_enabled_ (tracked in the header, mirroring what
    // setPDF417Enabled() sets on scanner_ directly) instead of querying
    // zbar for it.
    std::vector<zbar::zbar_symbol_type_t> allSyms;
    for (auto sym : allOneDSymbologies()) {
        if (sym == zbar::ZBAR_PDF417) continue;
        allSyms.push_back(sym);
    }
    allSyms.push_back(zbar::ZBAR_QRCODE);
    for (auto sym : allSyms) {
        int enabled = 0;
        scanner_.get_config(sym, zbar::ZBAR_CFG_ENABLE, enabled);
        target.set_config(sym, zbar::ZBAR_CFG_ENABLE, enabled);
    }
    target.set_config(zbar::ZBAR_PDF417, zbar::ZBAR_CFG_ENABLE, pdf417_enabled_ ? 1 : 0);

    int xDensity = 1, yDensity = 1;
    scanner_.get_config(zbar::ZBAR_NONE, zbar::ZBAR_CFG_X_DENSITY, xDensity);
    scanner_.get_config(zbar::ZBAR_NONE, zbar::ZBAR_CFG_Y_DENSITY, yDensity);
    target.set_config(zbar::ZBAR_NONE, zbar::ZBAR_CFG_X_DENSITY, xDensity);
    target.set_config(zbar::ZBAR_NONE, zbar::ZBAR_CFG_Y_DENSITY, yDensity);
}

// OpenCV QR detector
std::vector<BarcodeResult> BarcodeDetector::detectQRWithOpenCV(const cv::Mat& image, int x_offset, int y_offset) {
    return detectQRWithOpenCV(image, x_offset, y_offset, qr_detector_);
}

// PARALLEL DECODE: same logic as above, against an externally-owned
// cv::QRCodeDetector instead of the shared qr_detector_ member — see this
// method's header declaration comment for why.
std::vector<BarcodeResult> BarcodeDetector::detectQRWithOpenCV(const cv::Mat& image, int x_offset, int y_offset,
                                                                  cv::QRCodeDetector& qr) {
    std::vector<BarcodeResult> results;

    if (!use_opencv_qr_ || image.empty()) return results;

    try {
        std::vector<cv::Point> points;
        std::string decoded = qr.detectAndDecode(image, points);

        if (!decoded.empty() && points.size() >= 4) {
            BarcodeResult result;
            result.type = "QR-Code";
            result.data = decoded;
            result.confidence = 1.0;

            // Adjust coordinates for offset
            for (auto& pt : points) {
                pt.x += x_offset;
                pt.y += y_offset;
            }
            result.polygon = points;
            result.boundingBox = cv::boundingRect(points);
            results.push_back(result);
        }
    } catch (...) {
        // Silently fail
    }

    return results;
}

// Remove duplicates based on data content
// ─────────────────────────────────────────────────────────────────────────────
BarcodePolarity BarcodeDetector::classifyPolarity(const cv::Mat& gray, const cv::Rect& bbox) const
{
    if (gray.empty() || bbox.width <= 0 || bbox.height <= 0)
        return BarcodePolarity::ANY;

    // Sample a margin ring just OUTSIDE the code's own bounding box — this
    // is the barcode's "quiet zone" (background), which is what actually
    // determines polarity: a code printed as dark bars has a LIGHT quiet
    // zone around it (BLACK_ON_WHITE); a code printed as light bars on a
    // dark background has a DARK quiet zone (WHITE_ON_BLACK). Sampling
    // inside the code itself would be useless — any real barcode has
    // roughly balanced dark/light pixels inside its own box regardless of
    // polarity, since it's made of alternating bars either way.
    int margin = std::max(4, std::min(bbox.width, bbox.height) / 10);

    cv::Rect outer(bbox.x - margin, bbox.y - margin,
                   bbox.width + 2 * margin, bbox.height + 2 * margin);
    cv::Rect imageBounds(0, 0, gray.cols, gray.rows);
    outer &= imageBounds;
    cv::Rect inner = bbox & imageBounds;

    // If the margin got clipped away entirely (code fills ~the whole crop,
    // no room for a quiet-zone ring), there's nothing reliable to sample —
    // return ANY so the caller doesn't reject a code it simply can't judge.
    if (outer.width <= inner.width + 2 || outer.height <= inner.height + 2)
        return BarcodePolarity::ANY;

    // Quiet-zone mean = mean intensity of the outer ring, excluding the
    // inner (code) region — computed via the standard "sum(outer) minus
    // sum(inner)" trick rather than building a mask, since both rects are
    // known and axis-aligned.
    cv::Scalar outerSum = cv::sum(gray(outer));
    cv::Scalar innerSum = cv::sum(gray(inner));
    double outerPixels = static_cast<double>(outer.area());
    double innerPixels = static_cast<double>(inner.area());
    double ringPixels = outerPixels - innerPixels;
    if (ringPixels <= 0.0)
        return BarcodePolarity::ANY;

    double quietZoneMean = (outerSum[0] - innerSum[0]) / ringPixels;

    // Mid-gray threshold — a real print's quiet zone is either clearly
    // light (paper/label background) or clearly dark (inverted print), so
    // 128 is a robust enough split without needing Otsu here.
    return (quietZoneMean >= 128.0) ? BarcodePolarity::BLACK_ON_WHITE
                                     : BarcodePolarity::WHITE_ON_BLACK;
}

// ─────────────────────────────────────────────────────────────────────────────
void BarcodeDetector::removeDuplicates(std::vector<BarcodeResult>& results) {
    if (results.size() <= 1) return;

    std::vector<BarcodeResult> unique;
    std::set<std::string> seen;

    for (const auto& result : results) {
        std::string key = result.type + ":" + result.data;
        if (seen.find(key) == seen.end()) {
            unique.push_back(result);
            seen.insert(key);
        }
    }

    results = unique;
}

// Count unique codes in result set
int BarcodeDetector::countUniqueCodes(const std::vector<BarcodeResult>& results) {
    std::set<std::string> unique_data;
    for (const auto& r : results) {
        unique_data.insert(r.data);
    }
    return unique_data.size();
}

// PARALLEL DECODE (2026-09-08): extracted per-candidate escalation logic —
// see this method's header declaration comment for the full rationale.
// Every line of decode logic below is IDENTICAL to what used to be inline
// in decodeCandidateRegions()'s loop body; only the scanner/qr/results-
// container are now parameters instead of shared member state, which is
// what makes it safe to call from a worker thread. Writes into
// localResults (a THREAD-LOCAL vector, never the shared all_results) and
// appends its debug line to logOut instead of printing directly, so
// concurrent workers' output can't interleave into garbled console text.
void BarcodeDetector::decodeOneCandidate(const CodeRegionProposer::Candidate& cand,
                                          const cv::Mat& gray, const cv::Mat& image,
                                          zbar::ImageScanner& scanner, cv::QRCodeDetector& qr,
                                          std::vector<BarcodeResult>& localResults,
                                          std::ostringstream& logOut) {
    const cv::Rect& roi = cand.box;
    if (roi.width <= 0 || roi.height <= 0) return;

    auto candStart = clock_type::now();
    cv::Mat cropGray = gray(roi);
    cv::Mat cropColor = image(roi);
    size_t beforeCount = localResults.size();

    auto stageStart = clock_type::now();
    auto elapsedMs = [&]() {
        auto now = clock_type::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - stageStart).count();
        stageStart = now;
        return ms;
    };
    long t_raw = 0, t_qr = 0, t_binary = 0, t_upscale = 0, t_sharpen = 0;

    auto raw = scanWithZBar(cropGray, roi.x, roi.y, scanner);
    localResults.insert(localResults.end(), raw.begin(), raw.end());
    t_raw = elapsedMs();

    if (localResults.size() == beforeCount) {
        cv::Mat cropBinary;
        cv::threshold(cropGray, cropBinary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        auto binaryResults = scanWithZBar(cropBinary, roi.x, roi.y, scanner);
        localResults.insert(localResults.end(), binaryResults.begin(), binaryResults.end());
    }
    t_binary = elapsedMs();

    const int kMaxUpscaleCropDim = 650;
    if (localResults.size() == beforeCount
        && cropGray.cols <= kMaxUpscaleCropDim && cropGray.rows <= kMaxUpscaleCropDim) {
        cv::Mat cropScaled;
        cv::resize(cropGray, cropScaled, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
        cv::Mat cropScaledBinary;
        cv::threshold(cropScaled, cropScaledBinary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        auto scaledResults = scanWithZBar(cropScaledBinary, 0, 0, scanner);
        for (auto& r : scaledResults) {
            for (auto& pt : r.polygon) { pt.x = pt.x / 2 + roi.x; pt.y = pt.y / 2 + roi.y; }
            r.boundingBox.x = r.boundingBox.x / 2 + roi.x;
            r.boundingBox.y = r.boundingBox.y / 2 + roi.y;
            r.boundingBox.width /= 2;
            r.boundingBox.height /= 2;
        }
        localResults.insert(localResults.end(), scaledResults.begin(), scaledResults.end());
        t_upscale = elapsedMs();

        if (localResults.size() == beforeCount) {
            cv::Mat blurred;
            cv::GaussianBlur(cropScaled, blurred, cv::Size(), 2.0);
            cv::Mat sharpened;
            cv::addWeighted(cropScaled, 2.5, blurred, -1.5, 0, sharpened); // amount=1.5
            cv::Mat sharpenedBinary;
            cv::threshold(sharpened, sharpenedBinary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
            auto sharpenedResults = scanWithZBar(sharpenedBinary, 0, 0, scanner);
            if (sharpenedResults.empty()) {
                sharpenedResults = scanWithZBar(sharpened, 0, 0, scanner);
            }
            for (auto& r : sharpenedResults) {
                for (auto& pt : r.polygon) { pt.x = pt.x / 2 + roi.x; pt.y = pt.y / 2 + roi.y; }
                r.boundingBox.x = r.boundingBox.x / 2 + roi.x;
                r.boundingBox.y = r.boundingBox.y / 2 + roi.y;
                r.boundingBox.width /= 2;
                r.boundingBox.height /= 2;
            }
            localResults.insert(localResults.end(), sharpenedResults.begin(), sharpenedResults.end());
            t_sharpen = elapsedMs();

            if (localResults.size() == beforeCount) {
                cv::Mat blurred2;
                cv::GaussianBlur(cropScaled, blurred2, cv::Size(), 2.0);
                cv::Mat sharpened2;
                cv::addWeighted(cropScaled, 3.0, blurred2, -2.0, 0, sharpened2); // amount=2.0
                cv::Mat sharpened2Binary;
                cv::threshold(sharpened2, sharpened2Binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
                auto sharpened2Results = scanWithZBar(sharpened2Binary, 0, 0, scanner);
                if (sharpened2Results.empty()) {
                    sharpened2Results = scanWithZBar(sharpened2, 0, 0, scanner);
                }
                for (auto& r : sharpened2Results) {
                    for (auto& pt : r.polygon) { pt.x = pt.x / 2 + roi.x; pt.y = pt.y / 2 + roi.y; }
                    r.boundingBox.x = r.boundingBox.x / 2 + roi.x;
                    r.boundingBox.y = r.boundingBox.y / 2 + roi.y;
                    r.boundingBox.width /= 2;
                    r.boundingBox.height /= 2;
                }
                localResults.insert(localResults.end(), sharpened2Results.begin(), sharpened2Results.end());
                t_sharpen += elapsedMs();
            }
        }
    }

    double aspectRatio = static_cast<double>(std::max(roi.width, roi.height))
                          / std::max(1, std::min(roi.width, roi.height));
    if (localResults.size() == beforeCount && aspectRatio <= 6.0) {
        auto rawOpencv = detectQRWithOpenCV(cropColor, roi.x, roi.y, qr);
        localResults.insert(localResults.end(), rawOpencv.begin(), rawOpencv.end());
    }
    t_qr = elapsedMs();

    auto candElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                              clock_type::now() - candStart).count();
    if (debug_mode_) {
        logOut << "    [candidate " << roi.x << "," << roi.y << " " << roi.width << "x"
               << roi.height << "] " << candElapsedMs << "ms"
               << " (raw=" << t_raw << " bin=" << t_binary << " up=" << t_upscale
               << " sharp=" << t_sharpen << " qr=" << t_qr << ")";
        if (localResults.size() > beforeCount) {
            logOut << " -- found " << (localResults.size() - beforeCount) << " new code(s)";
        }
        logOut << "\n";
    }
}

// ADAPTATION 4: candidate-driven decode — see code_region_proposer.h for the
// full rationale. Runs CodeRegionProposer's cheap, decode-free localization
// ONCE over the whole image, then decodes only the crops it flagged, using
// the same variant escalation the old grid used per-cell (raw -> binary ->
// 2x-upscale+binary), but scoped to real candidates instead of every grid
// cell. Localization time is logged separately from decode time so the
// <50ms localization target can be checked directly against real hardware
// logs, not inferred from total pipeline time.
bool BarcodeDetector::decodeCandidateRegions(const cv::Mat& gray, const cv::Mat& image,
                                              std::vector<CodeRegionProposer::Candidate> candidates,
                                              long locElapsedMs,
                                              std::vector<BarcodeResult>& all_results,
                                              const std::function<bool()>& timedOut) {
    std::cout << "Phase 3: Candidate localization found " << candidates.size()
               << " region(s) in " << locElapsedMs << "ms" << std::endl;

    if (debug_mode_) {
        cv::Mat overlay = image.clone();
        if (overlay.channels() == 1) cv::cvtColor(overlay, overlay, cv::COLOR_GRAY2BGR);
        for (const auto& c : candidates) cv::rectangle(overlay, c.box, cv::Scalar(0, 255, 0), 2);
        saveDebugImage(overlay, "04_candidate_regions");
    }

    if (candidates.empty()) return false;

    // PARALLEL DECODE (2026-09-08): candidates now decode across worker
    // threads instead of one at a time. Each worker gets its OWN
    // zbar::ImageScanner (cloned from scanner_'s current config, see
    // cloneScannerConfig()) and OWN cv::QRCodeDetector, and accumulates
    // into its OWN local results vector -- nothing mutable is shared
    // between threads during the parallel section, which is what makes
    // this safe: zbar::ImageScanner and cv::QRCodeDetector both carry
    // internal decode state that is NOT safe to call concurrently from
    // the same instance (confirmed against zbar's C++ wrapper -- each
    // ImageScanner owns an independent zbar_image_scanner_t*, so N
    // independent instances have zero shared state by construction).
    //
    // ACCURACY: decode logic itself is byte-for-byte identical to the old
    // serial loop (see decodeOneCandidate() -- extracted, not rewritten).
    // What changed is WHERE each candidate's escalation runs, never WHAT
    // it does or in what order the escalation steps try within one
    // candidate. Every candidate is still independently decoded exactly
    // as before; only which CPU core does the work differs. Results are
    // merged into all_results and deduplicated ONCE, only after every
    // worker has finished -- no partial/interleaved merge that could let
    // one thread's in-progress state affect another's decode decisions.
    //
    // KNOWN BEHAVIORAL DIFFERENCE (not an accuracy change): the old loop
    // could break out early once all_results.size() >= max_total_codes_.
    // With independent worker threads that would require cross-thread
    // signaling to stop each other early -- skipped for simplicity, since
    // max_total_codes_ is set generously (sum of both category caps, see
    // setMaxTotalCodes()'s own comment) and every real test tonight
    // processed its full candidate list anyway without ever hitting that
    // cap mid-loop. All candidates are decoded; the result count is
    // capped (not truncated mid-work) after merging, below.
    unsigned int hwThreads = std::thread::hardware_concurrency();
    if (hwThreads == 0) hwThreads = 4; // fallback if undetectable
    size_t numWorkers = std::min({static_cast<size_t>(hwThreads),
                                   static_cast<size_t>(4),
                                   candidates.size()});
    numWorkers = std::max<size_t>(1, numWorkers);

    // DIAGNOSTIC (2026-09-08): added after a real-hardware log showed no
    // clean evidence parallelism was actually cutting Phase 3's wall time
    // -- estimating it by subtracting Phase 1/2/localization from the
    // TOTAL pipeline time gave a number LARGER than the plain serial sum
    // of all candidate times, which shouldn't happen if 4 threads were
    // genuinely dividing that work. That subtraction approach is exactly
    // the kind of imprecise inference this whole night has been trying to
    // move away from -- this measures Phase 3's own wall-clock time
    // directly instead, plus how many workers actually ran and each
    // worker's own total, so the next log answers "is this actually
    // faster" with a real number instead of arithmetic on other numbers.
    auto phase3Start = clock_type::now();
    std::cout << "  Dispatching " << candidates.size() << " candidate(s) across "
               << numWorkers << " worker thread(s) (hardware_concurrency="
               << hwThreads << ")" << std::endl;

    // Per-worker scanner/qr/results/log. Each vector element is
    // DEFAULT-CONSTRUCTED independently by the sized vector constructor
    // (guaranteed by the standard: "no copies are made" — every
    // ImageScanner gets its own fresh zbar_image_scanner_t*, every
    // QRCodeDetector its own independent Impl). Configured AFTER
    // construction, in place, by reference — never copied or returned by
    // value (see applyCurrentScannerConfigTo()'s own comment for the
    // use-after-free that would otherwise cause). Safe to configure here,
    // on the main thread, before any worker starts.
    std::vector<zbar::ImageScanner> workerScanners(numWorkers);
    std::vector<cv::QRCodeDetector> workerQrDetectors(numWorkers);
    std::vector<std::vector<BarcodeResult>> workerResults(numWorkers);
    std::vector<std::ostringstream> workerLogs(numWorkers);
    std::vector<long> workerElapsedMs(numWorkers, 0);
    for (size_t i = 0; i < numWorkers; i++) {
        applyCurrentScannerConfigTo(workerScanners[i]);
    }

    // PERF FIX (2026-09-08, based on real per-worker imbalance): static
    // round-robin assignment (candidate i -> worker i%numWorkers) was an
    // improvement over contiguous chunking, but real logs still showed
    // real imbalance -- one worker at 835ms, another finished at 411ms on
    // the same run, purely from which specific candidates happened to
    // land together in a fixed assignment. A dynamic work queue fixes
    // this properly: each thread pulls the NEXT unclaimed candidate the
    // moment it's free, via a single shared atomic counter, instead of
    // working through a fixed pre-assigned bucket. Fast threads
    // naturally pick up more work; slow ones just finish what they have.
    // Same safety profile as the round-robin version it replaces --
    // std::atomic<size_t>::fetch_add is inherently safe for concurrent
    // use, no new shared mutable state beyond it, and each candidate is
    // still claimed by exactly one thread (fetch_add is atomic, so two
    // threads can never claim the same index).
    std::atomic<size_t> nextCandidateIndex{0};
    std::vector<std::thread> workers;
    for (size_t w = 0; w < numWorkers; w++) {
        workers.emplace_back([this, w, &candidates, &gray, &image,
                               &workerScanners, &workerQrDetectors, &workerResults,
                               &workerLogs, &workerElapsedMs, &timedOut, &nextCandidateIndex]() {
            auto workerStart = clock_type::now();
            while (true) {
                if (timedOut()) break;
                size_t i = nextCandidateIndex.fetch_add(1, std::memory_order_relaxed);
                if (i >= candidates.size()) break;
                decodeOneCandidate(candidates[i], gray, image,
                                    workerScanners[w], workerQrDetectors[w],
                                    workerResults[w], workerLogs[w]);
            }
            workerElapsedMs[w] = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      clock_type::now() - workerStart).count();
        });
    }
    for (auto& t : workers) t.join();
    auto phase3ElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                clock_type::now() - phase3Start).count();
    std::cout << "  Phase 3 decode wall time: " << phase3ElapsedMs << "ms (per-worker: ";
    for (size_t w = 0; w < numWorkers; w++) {
        std::cout << workerElapsedMs[w] << (w + 1 < numWorkers ? "ms, " : "ms)");
    }
    std::cout << std::endl;

    // Merge — single-threaded from here, so plain insert + one dedup pass
    // is correct and matches the old loop's own end-of-run dedup.
    for (auto& wr : workerResults) {
        all_results.insert(all_results.end(), wr.begin(), wr.end());
    }
    if (debug_mode_) {
        for (auto& wl : workerLogs) {
            std::cout << wl.str();
        }
    }
    removeDuplicates(all_results);
    if (all_results.size() > static_cast<size_t>(max_total_codes_)) {
        all_results.resize(static_cast<size_t>(max_total_codes_));
    }

    std::cout << "  Total after Phase 3 (candidate-driven): " << all_results.size() << " code(s)" << std::endl;
    return true;
}

// Old grid-scan path — kept ONLY as a fallback for when localization finds
// zero candidates at all (e.g. a pathologically low-contrast frame the
// gradient map can't pick anything out of). Not run in the normal case.
// Unchanged from the pre-ADAPTATION-4 Phase 3 other than being moved into
// its own method — see code_region_proposer.h for why the primary path
// changed.
void BarcodeDetector::decodeGridFallback(const cv::Mat& gray, const cv::Mat& image,
                                          std::vector<BarcodeResult>& all_results,
                                          const std::function<bool()>& timedOut) {
    const int targetCellSize = 450;
    const int maxGridCells = 64;
    int gridCols = std::max(1, static_cast<int>(std::ceil(static_cast<double>(image.cols) / targetCellSize)));
    int gridRows = std::max(1, static_cast<int>(std::ceil(static_cast<double>(image.rows) / targetCellSize)));
    while (gridCols * gridRows > maxGridCells) {
        if (gridCols >= gridRows) gridCols--; else gridRows--;
        gridCols = std::max(1, gridCols);
        gridRows = std::max(1, gridRows);
    }

    std::cout << "  Grid fallback: " << gridCols << "x" << gridRows
               << " (target cell ~" << targetCellSize << "px)" << std::endl;

    int cellW = image.cols / gridCols;
    int cellH = image.rows / gridRows;
    int padX = std::max(20, cellW / 2);
    int padY = std::max(20, cellH / 2);

    auto scanGridPass = [&](int offsetX, int offsetY, const char* label) {
        for (int gy = 0; gy < gridRows && !timedOut(); gy++) {
            for (int gx = 0; gx < gridCols && !timedOut(); gx++) {
                if (all_results.size() >= static_cast<size_t>(max_total_codes_)) return;

                int x0 = std::max(0, gx * cellW + offsetX - padX);
                int y0 = std::max(0, gy * cellH + offsetY - padY);
                int x1 = std::min(image.cols, (gx + 1) * cellW + offsetX + padX);
                int y1 = std::min(image.rows, (gy + 1) * cellH + offsetY + padY);
                cv::Rect cellRoi(x0, y0, x1 - x0, y1 - y0);
                if (cellRoi.width <= 0 || cellRoi.height <= 0) continue;

                cv::Mat cellGray = gray(cellRoi);
                cv::Mat cellColor = image(cellRoi);

                auto cellZbar = scanWithZBar(cellGray, x0, y0);
                auto cellOpencv = detectQRWithOpenCV(cellColor, x0, y0);
                size_t beforeCount = all_results.size();
                all_results.insert(all_results.end(), cellZbar.begin(), cellZbar.end());
                all_results.insert(all_results.end(), cellOpencv.begin(), cellOpencv.end());

                if (all_results.size() == beforeCount) {
                    cv::Mat cellBinary;
                    cv::threshold(cellGray, cellBinary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
                    auto cellBinaryResults = scanWithZBar(cellBinary, x0, y0);
                    all_results.insert(all_results.end(), cellBinaryResults.begin(), cellBinaryResults.end());
                }

                if (all_results.size() == beforeCount) {
                    cv::Mat cellScaled;
                    cv::resize(cellGray, cellScaled, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
                    cv::Mat cellScaledBinary;
                    cv::threshold(cellScaled, cellScaledBinary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
                    auto cellUpscaledResults = scanWithZBar(cellScaledBinary, 0, 0);
                    for (auto &r : cellUpscaledResults) {
                        for (auto &pt : r.polygon) { pt.x = pt.x / 2 + x0; pt.y = pt.y / 2 + y0; }
                        r.boundingBox.x = r.boundingBox.x / 2 + x0;
                        r.boundingBox.y = r.boundingBox.y / 2 + y0;
                        r.boundingBox.width /= 2;
                        r.boundingBox.height /= 2;
                    }
                    all_results.insert(all_results.end(), cellUpscaledResults.begin(), cellUpscaledResults.end());
                }

                removeDuplicates(all_results);
                if (all_results.size() > beforeCount) {
                    std::cout << "    [" << label << "] Cell (" << gx << "," << gy << ") found "
                               << (all_results.size() - beforeCount) << " new code(s)" << std::endl;
                }
            }
        }
    };

    scanGridPass(0, 0, "pass1");
    std::cout << "  Total after grid fallback pass 1: " << all_results.size() << " code(s)" << std::endl;

    if (!timedOut() && all_results.size() < static_cast<size_t>(max_total_codes_)) {
        std::cout << "  Grid fallback pass 2: checkerboard-offset grid (half-cell shift)..." << std::endl;
        scanGridPass(cellW / 2, cellH / 2, "pass2-offset");
    }

    std::cout << "  Total after grid fallback: " << all_results.size() << " code(s)" << std::endl;
}

// INTELLIGENT ADAPTIVE DETECTION - ENHANCED FOR 1D BARCODES
CombinedDetectionResult BarcodeDetector::detect(const cv::Mat& image) {
    CombinedDetectionResult combined_result;
    combined_result.total_detected = 0;

    if (!initialized_ || image.empty()) {
        std::cerr << "Detector not initialized or image empty!" << std::endl;
        return combined_result;
    }

    auto start = clock_type::now();

    // ADAPTATION 3: timeout budget. Original had no top-level deadline (only
    // DataMatrixDetector did internally); this lambda is checked between
    // phases below, same "best effort between steps" caveat as the
    // DataMatrix timeout — neither zbar nor libdmtx support cancelling a
    // scan already in progress.
    auto timedOut = [&]() {
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                           clock_type::now() - start).count();
        return elapsed > timeout_ms_;
    };

    std::vector<BarcodeResult> all_results;

    std::cout << "\n=== Barcode Detection [" << image.cols << "x" << image.rows << "] ===" << std::endl;

    // Convert to grayscale once
    cv::Mat gray = preprocessImage(image);
    if (debug_mode_) saveDebugImage(gray, "00_input");

    // STRUCTURAL PERF FIX (2026-09-08): Phase 1+2's five whole-image scans
    // were measured at 4.5+ SECONDS combined on real hardware (61% of a
    // 7.3s total), confirmed consistently across three separate real logs.
    // These phases exist as a QUICK pre-check before the more thorough
    // Phase 3 -- but at full resolution (up to ~11MP on Rohit's actual
    // capture) they were anything but quick. Same principle already
    // validated twice tonight (DataMatrix's own 800px downscale, Phase 3
    // localization's 2400px downscale): barcodes stay readable at a
    // fraction of full resolution, so Phase 1/2 now scans a downscaled
    // copy instead. Phase 3 is UNCHANGED -- it still crops from the
    // full-resolution gray/image for decode, since the harder candidates
    // there genuinely need full detail (that's what the sharpening
    // escalation exists for).
    const int kPhase12MaxDim = 1600;
    cv::Mat gray12 = gray;
    cv::Mat image12 = image;
    double phase12Scale = 1.0;
    {
        int longSide = std::max(gray.cols, gray.rows);
        if (longSide > kPhase12MaxDim) {
            phase12Scale = static_cast<double>(kPhase12MaxDim) / longSide;
            cv::resize(gray, gray12, cv::Size(), phase12Scale, phase12Scale, cv::INTER_AREA);
            cv::resize(image, image12, gray12.size(), 0, 0, cv::INTER_AREA);
        }
    }
    // Maps a batch of BarcodeResult coordinates from Phase 1/2's downscaled
    // scan space back to full-resolution image space -- every Phase 1/2
    // scan call below runs against gray12/image12 and must pass its
    // results through this before they're usable (UI overlays, filter
    // rules, etc. all expect full-resolution coordinates).
    auto rescalePhase12 = [phase12Scale](std::vector<BarcodeResult>& results) {
        if (phase12Scale == 1.0) return;
        for (auto& r : results) {
            for (auto& pt : r.polygon) {
                pt.x = static_cast<int>(std::round(pt.x / phase12Scale));
                pt.y = static_cast<int>(std::round(pt.y / phase12Scale));
            }
            r.boundingBox.x = static_cast<int>(std::round(r.boundingBox.x / phase12Scale));
            r.boundingBox.y = static_cast<int>(std::round(r.boundingBox.y / phase12Scale));
            r.boundingBox.width = static_cast<int>(std::round(r.boundingBox.width / phase12Scale));
            r.boundingBox.height = static_cast<int>(std::round(r.boundingBox.height / phase12Scale));
        }
    };

    bool finish_early = false;

    // STRUCTURAL PERF FIX v2 (2026-09-08, based on the first fully clean
    // production number tonight — debug-mode overhead was masking this
    // until now): Phase 1+2's whole-image zbar/QR scanning is 44% of
    // total time (1043 of 2393ms) and has found ZERO codes in every
    // single log across the whole night, real or sandbox, for this
    // project's actual multi-code detection areas. That's not
    // coincidence -- Phase 1/2 exist as a quick pre-check for the SIMPLE
    // case (1-2 large codes filling most of the frame), where a single
    // whole-image scan can succeed faster than the full localization+
    // parallel-decode pipeline. For a detection area configured to
    // expect MANY codes, that quick-scan almost never has a chance of
    // succeeding in one shot -- many small codes scattered across a
    // busy scene is exactly the case Phase 3's candidate-driven approach
    // exists for. max_total_codes_ (already set from the UI's "Code
    // Number" fields, summed across 1D+2D — see setMaxTotalCodes()'s own
    // comment) is a direct, already-available signal for which case this
    // is: a user only configures a high expected count when they
    // genuinely expect many codes. Skips Phase 1's zbar/QR scanning and
    // all of Phase 2 above that threshold, going straight to DataMatrix
    // (kept — it's cheap, ~95ms, and independent of this) then Phase 3.
    // For a real single/few-code detection area (max_total_codes_ small),
    // behavior is completely unchanged -- Phase 1/2 still run exactly as
    // before, preserving their fast-path value for that case.
    const int kManyCodesThreshold = 3;
    bool skipQuickScan = (max_total_codes_ > kManyCodesThreshold);
    int phase1_count = 0;

    // ============================================================
    // PHASE 1: QUICK FULL-IMAGE SCAN
    // ============================================================
    if (skipQuickScan) {
        std::cout << "Phase 1: SKIPPED (max_total_codes_=" << max_total_codes_
                   << " > " << kManyCodesThreshold << " -- detection area configured for "
                   << "many codes, whole-image quick scan has never succeeded for this "
                   << "case; going straight to DataMatrix + Phase 3)" << std::endl;
    } else {
        std::cout << "Phase 1: Quick scan..." << std::endl;
    }

    // FINE-GRAINED PROFILING (2026-09-08): extending the same per-stage
    // timing already used in Phase 3 to Phase 1+2, which had ZERO timing
    // coverage until now. Necessary because: candidate loop (Phase 3) sums
    // to 645ms and localization to 455ms in Rohit's own real log, against
    // an 8.3s total -- ~7.2s is happening somewhere in Phase 1/2, and my
    // sandbox estimates for those phases have now been wrong twice in a
    // row (predicted a ~1.5s total improvement from the Phase 1 QR gate;
    // real hardware showed no measurable change). Rather than guess a
    // third mechanism, this makes Phase 1/2 show their own real numbers
    // the same way Phase 3 already does.
    auto phaseStageStart = clock_type::now();
    auto phaseElapsedMs = [&]() {
        auto now = clock_type::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - phaseStageStart).count();
        phaseStageStart = now;
        return ms;
    };

    // VIZBOT CHANGE (2026-09-17): a lambda so the same quick scan can also run
    // after localization, when it proposes nothing -- see the call below.
    auto runQuickScan = [&]() {
        // 1a. Standard grayscale scan
        auto phase1_zbar = scanWithZBar(gray12, 0, 0);
        rescalePhase12(phase1_zbar);
        all_results.insert(all_results.end(), phase1_zbar.begin(), phase1_zbar.end());
        long t_p1_zbar = phaseElapsedMs();

        // PERF FIX (2026-09-07, measured against Rohit's real image): same
        // class of fix already validated in Phase 3's decodeCandidateRegions —
        // this OpenCV QR call used to run unconditionally on the WHOLE image,
        // regardless of whether the zbar scan just above it already found
        // codes. Measured directly on the real 3042x1951 image: 149ms for this
        // call alone, on top of 176ms for the whole-image zbar scan right
        // before it — and that's before Phase 1's binary/inverted scans or
        // Phase 2's high-contrast/adaptive scans, which add up to ~500ms more
        // (measured separately). For a multi-code scene like this one, Phase
        // 1+2 doesn't even succeed (finds 5 of 12) before Phase 3 does the
        // real work — so this whole-image QR pass was being paid in full and
        // still contributing nothing on the harder images where it matters
        // most. Gated the same way as Phase 3's equivalent call.
        if (phase1_zbar.empty()) {
            auto phase1_opencv = detectQRWithOpenCV(image12, 0, 0);
            rescalePhase12(phase1_opencv);
            all_results.insert(all_results.end(), phase1_opencv.begin(), phase1_opencv.end());
        }
        long t_p1_qr = phaseElapsedMs();

        // 1c. CRITICAL: Binary threshold (often needed for 1D barcodes)
        cv::Mat binary;
        cv::threshold(gray12, binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        if (debug_mode_) saveDebugImage(binary, "01_binary_phase1");

        auto phase1_binary = scanWithZBar(binary, 0, 0);
        rescalePhase12(phase1_binary);
        all_results.insert(all_results.end(), phase1_binary.begin(), phase1_binary.end());
        long t_p1_binary = phaseElapsedMs();

        // ADAPTATION 3: explicit polarity handling. BLACK_ON_WHITE/ANY use the
        // binary pass above as-is; WHITE_ON_BLACK additionally tries the
        // inverted binary, which the original never did explicitly (it relied
        // on Otsu picking a threshold direction implicitly).
        long t_p1_inverted = 0;
        if (polarity_ == BarcodePolarity::WHITE_ON_BLACK || polarity_ == BarcodePolarity::ANY) {
            cv::Mat inverted;
            cv::bitwise_not(binary, inverted);
            auto phase1_inverted = scanWithZBar(inverted, 0, 0);
            rescalePhase12(phase1_inverted);
            all_results.insert(all_results.end(), phase1_inverted.begin(), phase1_inverted.end());
            t_p1_inverted = phaseElapsedMs();
        }

        removeDuplicates(all_results);
        phase1_count = static_cast<int>(all_results.size());
        std::cout << "  Found: " << phase1_count << " code(s)"
                   << " [zbar=" << t_p1_zbar << "ms qr=" << t_p1_qr << "ms binary=" << t_p1_binary
                   << "ms inverted=" << t_p1_inverted << "ms]" << std::endl;
    };
    bool quickScanDone = !skipQuickScan;
    if (!skipQuickScan) runQuickScan();

    // PERF FIX (2026-09-08): localization (CodeRegionProposer::
    // proposeRegions) is independent, read-only work on the same `gray`
    // image DataMatrix detection also scans -- previously these ran
    // strictly sequentially (DataMatrix's own hard-capped wait, THEN
    // localization started only after that returned), paying both costs
    // in full even though nothing about one depends on the other.
    // Launched here, concurrently with DataMatrix below, instead.
    // Joined just before Phase 3 actually needs the result (see that call
    // site) -- if finish_early ends up true before then (rare for this
    // project's actual multi-code detection areas, since Phase 1 is
    // skipped for those), the computed candidates are just unused, not a
    // correctness issue, just a few wasted CPU cycles in an already-rare
    // case.
    std::thread localizationThread;
    std::vector<CodeRegionProposer::Candidate> localizationCandidates;
    long localizationElapsedMs = 0;
    if (!finish_early && !timedOut() && image.cols > 200) {
        localizationThread = std::thread([&gray, &localizationCandidates, &localizationElapsedMs]() {
            auto locStart = clock_type::now();
            localizationCandidates = CodeRegionProposer::proposeRegions(gray);
            localizationElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                         clock_type::now() - locStart).count();
        });
    }

    // DataMatrix detection — ADAPTATION 2: uses the owned m_dmtxDetector
    // member (per-instance), not a function-local `static`, and is gated
    // on datamatrix_enabled_ (ADAPTATION 3 — set from
    // CodeDetectionParams::twoDCodeTypes containing "DMCode"). Kept
    // unconditional even when the quick-scan above is skipped -- it
    // detects a different code type entirely, independent of whatever the
    // zbar-based scanning above did or didn't find.
    //
    // VIZBOT CHANGE (2026-09-17, user-approved): the scan now runs to its
    // own deadline (DataMatrixDetector's timeout_ms_, 1000 ms) instead of
    // being abandoned after 80 ms, so it runs on a JOINED thread alongside
    // localization and Phase 3's decode rather than in front of them, and
    // its results are merged just before Phase 4. On the 12-code tray this
    // keeps the total at 2.0-3.0 s instead of adding the whole budget
    // serially (2.6-3.6 s).
    std::vector<DataMatrixResult> dm_results;
    std::thread dataMatrixThread;
    long t_dm = 0;
    if (datamatrix_enabled_) {
        dataMatrixThread = std::thread([this, &gray, &dm_results, &t_dm]() {
            const auto dmStart = clock_type::now();
            dm_results = m_dmtxDetector.detect(gray, 0, 0);
            t_dm = std::chrono::duration_cast<std::chrono::milliseconds>(
                       clock_type::now() - dmStart).count();
        });
    }
    auto mergeDataMatrix = [&]() {
        if (!dataMatrixThread.joinable()) return;
        dataMatrixThread.join();
        std::cout << "  DataMatrix call: " << t_dm << "ms" << std::endl;
        if (!dm_results.empty()) {
            for (const auto &dr : dm_results) {
                BarcodeResult b;
                b.type = dr.type;
                b.data = dr.data;
                b.confidence = dr.confidence;
                b.polygon = dr.polygon;
                b.boundingBox = dr.boundingBox;
                all_results.push_back(b);
            }
            removeDuplicates(all_results);
            std::cout << "  DataMatrix found: " << dm_results.size() << " entry(ies)" << std::endl;
        }
        if (all_results.size() >= static_cast<size_t>(max_total_codes_))
            finish_early = true;
    };

    // Early exit if we have 2+ codes
    if (phase1_count >= max_total_codes_) {
        std::cout << "  ✓ Multiple codes detected early!" << std::endl;
        finish_early = true;
    }

    // BUGFIX (2026-09-08, caught in review before shipping): the join for
    // localizationThread must be UNCONDITIONAL from this point on, not
    // gated behind the same "!finish_early && !timedOut() && image.cols >
    // 200" check used for whether to actually USE its result below. That
    // check can evaluate differently here than it did when the thread was
    // launched (e.g. DataMatrix just found >= max_total_codes_ and set
    // finish_early = true, right above) -- if the join were still inside
    // that same conditional, the thread could be left joinable when it's
    // destroyed, and a joinable std::thread's destructor calls
    // std::terminate(). Joining here, unconditionally, whether or not the
    // result ends up used, is what makes this safe regardless of how
    // finish_early/timedOut() change between launch and this point.
    if (localizationThread.joinable()) localizationThread.join();

    // VIZBOT CHANGE (2026-09-17, user-approved): skipping Phase 1/2 for a
    // "many codes" area assumes Phase 3 will find them. When localization
    // proposes NOTHING -- a QR on a slanted face (dm2.jpg), a small image,
    // anything without 1D bar texture -- the skip saves nothing and loses
    // the only passes that read it (dm2's QR is read by Phase 2's adaptive
    // threshold alone), so run them after all. Areas where localization
    // does propose candidates (the 12-code tray) are unaffected.
    if (skipQuickScan && localizationCandidates.empty() && !finish_early && !timedOut()) {
        std::cout << "Phase 1: localization proposed no candidates -- running the quick scan after all"
                  << std::endl;
        skipQuickScan = false;
        quickScanDone = true;
        phaseElapsedMs(); // reset checkpoint
        runQuickScan();
        if (phase1_count >= max_total_codes_) finish_early = true;
    }

    // ============================================================
    // PHASE 2: STREAMLINED DETECTION
    // ============================================================
    // VIZBOT CHANGE (2026-09-17): a lambda for the same reason as runQuickScan.
    auto runPhase2 = [&]() {
        std::cout << "Phase 2: Streamlined detection..." << std::endl;
        phaseElapsedMs(); // reset checkpoint

        // 2a. High contrast
        cv::Mat contrasted;
        gray12.convertTo(contrasted, -1, 2.5, 0);
        if (debug_mode_) saveDebugImage(contrasted, "02_high_contrast");

        auto phase2a = scanWithZBar(contrasted, 0, 0);
        rescalePhase12(phase2a);
        all_results.insert(all_results.end(), phase2a.begin(), phase2a.end());
        removeDuplicates(all_results);
        long t_p2_contrast = phaseElapsedMs();
        std::cout << "  High-contrast pass: " << t_p2_contrast << "ms" << std::endl;

        // Early exit check
        if (all_results.size() >= static_cast<size_t>(max_total_codes_)) {
            std::cout << "  ✓ Multiple codes found - stopping Phase 2!" << std::endl;
            finish_early = true;
        }

        // 2b. Adaptive threshold (only if needed)
        if (!finish_early && !timedOut()) {
            cv::Mat adaptive;
            cv::adaptiveThreshold(gray12, adaptive, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv::THRESH_BINARY, 21, 5);
            if (debug_mode_) saveDebugImage(adaptive, "03_adaptive");

            auto phase2b = scanWithZBar(adaptive, 0, 0);
            rescalePhase12(phase2b);
            all_results.insert(all_results.end(), phase2b.begin(), phase2b.end());
            removeDuplicates(all_results);
            long t_p2_adaptive = phaseElapsedMs();
            std::cout << "  Adaptive-threshold pass: " << t_p2_adaptive << "ms" << std::endl;
        }

        std::cout << "  Total after Phase 2: " << all_results.size() << " code(s)" << std::endl;

        if (all_results.size() >= static_cast<size_t>(max_total_codes_)) {
            std::cout << "  ✓ Multiple codes found!" << std::endl;
            finish_early = true;
        }
    };
    if (!skipQuickScan && !finish_early && !timedOut()) runPhase2();

    // ============================================================
    // PHASE 3: REGION-BASED DETECTION (adaptive grid)
    // ============================================================
    // REAL BUG FOUND from a genuine multi-code test image (a 3x4 grid of
    // separate meters, 12 candidate codes): this phase used to split the
    // image into exactly TWO regions (left half / right half) — adequate
    // for "one code on each side," but structurally incapable of
    // isolating codes arranged in a denser grid. Worse, the right-half
    // scan only ran `if (all_results.size() < 2)` -- once Phase 1 found
    // its first few codes (as it reliably does even on a busy image),
    // that condition went false and the right half was never scanned at
    // all, confirmed directly: the original console log only ever showed
    // "Scanning left region," never "right region," on the real test
    // image. Replaced with an adaptive grid, sized to how many codes are
    // still needed (not hardcoded to 2), with each cell padded so a code
    // sitting near a cell boundary isn't split unreadably across two
    // scans. Cell count is intentionally capped (see maxGridCells below)
    // and each cell uses fewer variants than the old single left-region
    // scan (2 instead of 5) specifically to keep this bounded on a large
    // grid -- correctness over raw thoroughness given phase 1/2 already
    // provide the deep multi-variant pass.
    if (!finish_early && !timedOut() && image.cols > 200) {
        // ADAPTATION 4: candidate-driven localization replaces the old
        // grid scan as the primary path — see code_region_proposer.h for
        // the full rationale (grid cost scaled with cell count x variants
        // x passes, not with actual code count, which is why it kept
        // growing: 16.9s -> 25.1s in sandbox for the checkerboard pass
        // alone). The grid itself is kept below as decodeGridFallback(),
        // used ONLY if localization finds zero candidates at all.
        //
        // localizationThread (launched concurrently with DataMatrix,
        // above) is joined here, right where its result is actually
        // needed — not immediately after starting it, so DataMatrix's own
        // ~95ms hard-capped wait and localization's ~400-500ms genuinely
        // overlap instead of running back-to-back.
        if (localizationThread.joinable()) localizationThread.join();
        bool foundCandidates = decodeCandidateRegions(gray, image, localizationCandidates,
                                                        localizationElapsedMs, all_results, timedOut);
        if (!foundCandidates && !timedOut()) {
            /*
             * VIZBOT CHANGE (2026-09-18): the grid decodes every cell of the
             * image with several variants each -- on a 12 MP photo that is 63
             * cells and it only ends on the algorithm timeout (measured: 90-121 s
             * on Image_20260720162341404, which contains no code at all). The
             * whole-image and full-resolution passes below cover the same ground
             * for a few seconds, so the grid is kept for images small enough for
             * it to be cheap.
             */
            if (std::max(image.cols, image.rows) <= kPhase12MaxDim) {
                std::cout << "  No candidates from fast localization -- falling back to grid scan" << std::endl;
                decodeGridFallback(gray, image, all_results, timedOut);
            } else {
                std::cout << "  No candidates from fast localization -- skipping the grid scan on a "
                          << image.cols << "x" << image.rows
                          << " image; the whole-image passes below cover it" << std::endl;
            }
        }

        if (all_results.size() >= static_cast<size_t>(max_total_codes_)) {
            finish_early = true;
        }
    }
    mergeDataMatrix();

    /*
     * VIZBOT CHANGE (2026-09-18): Phase 3's candidates did not fill the code
     * number, so the whole-image passes the "many codes" skip removed run now.
     * Measured on the operator's uploaded photos with code number 12+5: a single
     * barcode filling a close-up (IMG_8818, the four annotated_* photos) is found
     * by the Phase 1 zbar/binary passes and NOT by candidate localization, and
     * IMG_8815 went from 2 of 4 codes to 4 of 4. Costs ~1.5-2 s on a 12 MP photo,
     * and nothing at all once the code number is reached -- so setting the code
     * number to the count actually present is still the fastest configuration.
     */
    if (!quickScanDone && !finish_early && !timedOut()
        && all_results.size() < static_cast<size_t>(max_total_codes_)) {
        std::cout << "Phase 1/2: after Phase 3, still " << all_results.size()
                  << " of " << max_total_codes_
                  << " code(s) -- running the whole-image passes" << std::endl;
        quickScanDone = true;
        phaseElapsedMs();
        runQuickScan();
        if (!finish_early && !timedOut()) runPhase2();
        removeDuplicates(all_results);
    }

    /*
     * VIZBOT CHANGE (2026-09-18): last resort -- ONE zbar pass over the image at
     * its own resolution. Phase 1/2 scan a 1600 px copy for speed, and a label
     * whose bars are fine at 12 MP survives neither that downscale nor the
     * variance localization: Image_20260529101909387's fourth barcode is read by
     * exactly this pass and by nothing else (zbar finds all four in 1.2 s at full
     * resolution, none at 1600/2400/3200). Measured 1.2-2.4 s on the operator's
     * 12 MP photos, and it only runs when the code number has not been reached.
     */
    if (!finish_early && !timedOut()
        && all_results.size() < static_cast<size_t>(max_total_codes_)
        && std::max(gray.cols, gray.rows) > kPhase12MaxDim) {
        phaseElapsedMs();
        auto fullRes = scanWithZBar(gray, 0, 0);
        const size_t before = all_results.size();
        all_results.insert(all_results.end(), fullRes.begin(), fullRes.end());
        removeDuplicates(all_results);
        std::cout << "Full-resolution pass: " << phaseElapsedMs() << "ms, "
                  << (all_results.size() - before) << " new code(s), "
                  << all_results.size() << " total" << std::endl;
        if (all_results.size() >= static_cast<size_t>(max_total_codes_))
            finish_early = true;
    }

    // ============================================================
    // PHASE 4: UPSCALED / DOWNSAMPLED DETECTION
    // ============================================================
    // ADAPTATION 3: downsampling_enabled_ (from CodeDetectionParams::
    // downsamplingEnabled) takes priority when set — the Hikrobot doc's
    // "Downsampling Mode" is for LARGE dense codes, the opposite case from
    // the original's "upscale small codes" Phase 4. Both are cheap single
    // passes so there's no harm trying whichever applies.
    // BUGFIX: previously `downsampling_enabled_` alone gated this branch,
    // which meant enabling Downsampling Mode on a SMALL crop would
    // pyrDown() it even smaller (actively hurting decode) AND skip the
    // upscale branch below via this if/else-if, since the toggle being on
    // was sufficient regardless of actual image size. Downsampling Mode
    // is documented (Hikrobot doc) as being for LARGE dense codes — now
    // gated on image size too, matching the upscale branch's own
    // size check (inverted), so a small image always gets upscaled
    // regardless of whether the toggle happens to be on.
    if (!finish_early && !timedOut() && downsampling_enabled_
        && image.cols >= 600 && image.rows >= 400) {
        std::cout << "Phase 4: Downsampled detection..." << std::endl;
        cv::Mat downscaled;
        cv::pyrDown(gray, downscaled);

        cv::Mat downscaled_binary;
        cv::threshold(downscaled, downscaled_binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        auto downscaled_results = scanWithZBar(downscaled_binary, 0, 0);
        for (auto& result : downscaled_results) {
            for (auto& pt : result.polygon) { pt.x *= 2; pt.y *= 2; }
            result.boundingBox.x *= 2; result.boundingBox.y *= 2;
            result.boundingBox.width *= 2; result.boundingBox.height *= 2;
        }
        all_results.insert(all_results.end(), downscaled_results.begin(), downscaled_results.end());
        removeDuplicates(all_results);
        std::cout << "  Total after Phase 4 (downsampled): " << all_results.size() << " code(s)" << std::endl;
    }
    else if (!finish_early && !timedOut() && (image.cols < 600 || image.rows < 400)) {
        std::cout << "Phase 4: Upscaled detection (2x)..." << std::endl;

        cv::Mat scaled;
        cv::resize(gray, scaled, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);

        cv::Mat scaled_binary;
        cv::threshold(scaled, scaled_binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        auto scaled_results = scanWithZBar(scaled_binary, 0, 0);

        for (auto& result : scaled_results) {
            for (auto& pt : result.polygon) {
                pt.x /= 2;
                pt.y /= 2;
            }
            result.boundingBox.x /= 2;
            result.boundingBox.y /= 2;
            result.boundingBox.width /= 2;
            result.boundingBox.height /= 2;
        }

        all_results.insert(all_results.end(), scaled_results.begin(), scaled_results.end());
        removeDuplicates(all_results);

        if (debug_mode_ && !scaled_results.empty()) {
            saveDebugImage(scaled_binary, "07_scaled_2x");
        }

        std::cout << "  Total after Phase 4: " << all_results.size() << " code(s)" << std::endl;
    }

    // FILTER: Remove noise (tiny bounding box + near-empty payload — this is
    // an always-on sanity filter, separate from the user-configurable
    // CodeFilterRule applied later in CodeDetectionTool::execute())
    //
    // BUGFIX: also filters by actual polarity here now. Previously
    // `polarity_` only controlled which extra scan passes were tried
    // (see the WHITE_ON_BLACK/ANY branch back in Phase 1) — it never
    // stopped a code of the "wrong" polarity from being returned, because
    // zbar decodes intensity edges regardless of direction and will happily
    // find a black-on-white code whether or not an inverted pass was also
    // tried. Real restriction happens here, post-decode, by sampling each
    // result's own quiet zone via classifyPolarity().
    std::vector<BarcodeResult> filtered_results;
    for (const auto& result : all_results) {
        bool is_tiny = (result.boundingBox.width < 10 || result.boundingBox.height < 10);
        bool is_short_data = (result.data.length() <= 2);

        if (is_tiny && is_short_data) {
            std::cout << "  Filtered noise: " << result.type << " \"" << result.data << "\"" << std::endl;
            continue;
        }

        if (polarity_ != BarcodePolarity::ANY) {
            BarcodePolarity actual = classifyPolarity(gray, result.boundingBox);
            // ANY from classifyPolarity() means "couldn't sample a quiet
            // zone reliably" — pass it through rather than reject on an
            // inconclusive read (see classifyPolarity()'s own comment).
            if (actual != BarcodePolarity::ANY && actual != polarity_) {
                std::cout << "  Filtered polarity mismatch: " << result.type
                          << " \"" << result.data << "\" (wanted "
                          << (polarity_ == BarcodePolarity::BLACK_ON_WHITE ? "BLACK_ON_WHITE" : "WHITE_ON_BLACK")
                          << ", got " << (actual == BarcodePolarity::BLACK_ON_WHITE ? "BLACK_ON_WHITE" : "WHITE_ON_BLACK")
                          << ")" << std::endl;
                continue;
            }
        }

        filtered_results.push_back(result);
    }

    all_results = filtered_results;
    removeDuplicates(all_results);

    combined_result.barcodes = all_results;
    combined_result.total_detected = static_cast<int>(all_results.size());

    auto end = clock_type::now();
    combined_result.detection_time_ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    // Summary
    std::cout << "\n=== Detection Complete ===" << std::endl;
    std::cout << "Total codes detected: " << combined_result.total_detected << std::endl;
    std::cout << "Processing time: " << combined_result.detection_time_ms << " ms" << std::endl;

    for (size_t i = 0; i < all_results.size(); i++) {
        std::cout << "  [" << (i+1) << "] " << all_results[i].type
                  << " -> \"" << all_results[i].data << "\"" << std::endl;
    }
    std::cout << "========================\n" << std::endl;

    return combined_result;
}

cv::Mat BarcodeDetector::enhanceContrast(const cv::Mat& image) {
    cv::Mat enhanced;
    cv::equalizeHist(image, enhanced);
    return enhanced;
}

cv::Mat BarcodeDetector::adaptivePreprocess(const cv::Mat& image) {
    cv::Mat processed;
    cv::adaptiveThreshold(image, processed, 255,
                         cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                         cv::THRESH_BINARY, 11, 2);
    return processed;
}

std::vector<cv::Mat> BarcodeDetector::preprocessMultiScale(const cv::Mat& image) {
    std::vector<cv::Mat> variants;
    cv::Mat gray = preprocessImage(image);
    variants.push_back(gray);
    return variants;
}

std::vector<BarcodeResult> BarcodeDetector::detectWithZBar(const cv::Mat& image) {
    return scanWithZBar(image, 0, 0);
}

std::vector<BarcodeResult> BarcodeDetector::detectMultiScale(const cv::Mat& image) {
    return scanWithZBar(image, 0, 0);
}

std::vector<BarcodeResult> BarcodeDetector::detectByRegions(const cv::Mat& image) {
    return std::vector<BarcodeResult>();
}

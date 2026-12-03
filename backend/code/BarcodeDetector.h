#ifndef BARCODE_DETECTOR_H
#define BARCODE_DETECTOR_H

/*  barcode_detector.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  PORTED FROM: user-supplied barcode_detector.h/.cpp (zbar-based 1D + QR
 *  detector, "INTELLIGENT ADAPTIVE DETECTION"). Kept deliberately close to the
 *  original — same class name, same BarcodeResult/CombinedDetectionResult
 *  structs, same multi-phase scanning strategy in detect(). This header stays
 *  Qt-free (std::string/std::vector only), matching the original design, so
 *  it can be unit-tested or reused outside the Qt app if needed.
 *
 *  ── ADAPTATIONS MADE WHEN PORTING (see code_detection_integration_architecture.md §3.6) ──
 *
 *  1. Per-ROI decode, not whole-frame: no change needed here — detect(image)
 *     already accepts any cv::Mat; CodeDetectionTool now passes it a single
 *     detection-area crop instead of a full frame. The multi-phase pipeline
 *     (Phase 1-4 in the .cpp) is unchanged and still useful per-crop, since
 *     one crop can itself contain multiple codes (doc's "Code Number" can be
 *     >1 per detection area).
 *
 *  2. THREAD-SAFETY FIX: the original had `static DataMatrixDetector
 *     dm_detector;` as a function-local static inside detect() — shared
 *     across EVERY BarcodeDetector instance and EVERY calling thread. Now a
 *     proper member (m_dmtxDetector below), so each CodeDetectionTool's own
 *     BarcodeDetector (owned via ZbarDmtxCodeEngine) has its own DataMatrix
 *     session — safe for ProjectTabWidget::runAsync()'s QtConcurrent::run,
 *     where two Code Detection projects (or Run All) can execute concurrently.
 *
 *  3. CodeDetectionParams-driven configuration — three new setters below
 *     (setEnabledOneDTypes / setPolarity / setDownsamplingEnabled /
 *     setTimeoutMs), called by ZbarDmtxCodeEngine before each decode() from
 *     the current CodeDetectionParams, instead of the original's "always
 *     scan everything, always try every phase" behavior. Defaults preserve
 *     the original behavior exactly (all types enabled, ANY polarity, no
 *     extra downsampling, generous timeout) so an unconfigured instance
 *     behaves identically to before.
 *
 *  4. RotatedROI angle: NOT handled here — BarcodeResult::polygon already
 *     carries the corner points (unchanged from original); the angle
 *     conversion via cv::minAreaRect() happens in ZbarDmtxCodeEngine when
 *     building CodeRegionResult, not in this class.
 *
 *  Symbology name strings used by setEnabledOneDTypes(), matching
 *  CodeDetectionParams::oneDCodeTypes values (models/code_detection_params.h):
 *  "Code39","Code128","Codabar","EAN8","EAN13","UPCA","UPCE","ITF25","Code93"
 */

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <functional>
#include <sstream>
#include <zbar.h>

#include "DataMatrixDetector.h"   // for the m_dmtxDetector member (adaptation 2)
#include "CodeRegionProposer.h"  // ADAPTATION 4: fast candidate localization, replaces Phase 3 grid

struct BarcodeResult {
    std::string type;
    std::string data;
    std::vector<cv::Point> polygon;
    cv::Rect boundingBox;
    double confidence;
};

struct CombinedDetectionResult {
    std::vector<BarcodeResult> barcodes;
    double detection_time_ms;
    int total_detected;
};

// Polarity — mirrors CodePolarity in models/code_detection_params.h without
// depending on it (keeps this header Qt/model-free, per the original design)
enum class BarcodePolarity {
    BLACK_ON_WHITE = 0,
    WHITE_ON_BLACK = 1,
    ANY            = 2
};

class BarcodeDetector {
public:
    BarcodeDetector();
    ~BarcodeDetector();

    bool initialize();
    CombinedDetectionResult detect(const cv::Mat& image);

    void setEnhanceImage(bool enhance) { enhance_image_ = enhance; }
    void setMultiDetect(bool multi) { multi_detect_ = multi; }
    void setUseOpenCVQR(bool use) { use_opencv_qr_ = use; }
    void setMultiScale(bool multi) { use_multiscale_ = multi; }
    void setDebugMode(bool debug) { debug_mode_ = debug; }

    // ── Adaptation 3: CodeDetectionParams-driven config (new) ─────────────────
    // Enable only the given 1D symbology names for the NEXT initialize() call
    // and any already-open scanner_ (applied immediately via set_config).
    // Empty vector = enable all supported types (matches original behavior).
    void setEnabledOneDTypes(const std::vector<std::string>& typeNames);
    void setQREnabled(bool enabled);
    // PDF417 is a real zbar symbology (ZBAR_PDF417, confirmed against the
    // actual zbar.h header) — wired the same way as QR, straight to the
    // scanner's own config, no supplemental engine needed.
    void setPDF417Enabled(bool enabled);
    void setDataMatrixEnabled(bool enabled) { datamatrix_enabled_ = enabled; }

    void setPolarity(BarcodePolarity polarity) { polarity_ = polarity; }
    void setDownsamplingEnabled(bool enabled) { downsampling_enabled_ = enabled; }
    void setTimeoutMs(int ms) { timeout_ms_ = ms; }

    // BUGFIX: the multi-phase scan used to stop after finding just 2 codes
    // total, hardcoded, regardless of how many the user's Code Number
    // settings actually asked for — fine for a typical industrial part
    // with 1-2 codes, but it silently abandons the scan partway through a
    // busy multi-code image, skipping enhancement phases that would have
    // found the rest. Set generously (sum of both category caps) by
    // ZbarDmtxCodeEngine — see its decode() for the actual value passed.
    void setMaxTotalCodes(int maxCodes) { max_total_codes_ = std::max(1, maxCodes); }

    // Access the owned DataMatrix sub-detector (e.g. to forward min/max size
    // config from CodeDetectionParams if you add that knob later)
    DataMatrixDetector& dataMatrixDetector() { return m_dmtxDetector; }

private:
    zbar::ImageScanner scanner_;
    cv::QRCodeDetector qr_detector_;

    // Adaptation 2: member, not a function-local `static` — see banner above.
    DataMatrixDetector m_dmtxDetector;

    bool enhance_image_;
    bool multi_detect_;
    bool use_opencv_qr_;
    bool use_multiscale_;
    bool debug_mode_;
    bool initialized_;

    // Adaptation 3 state
    bool datamatrix_enabled_ = true;
    // BUGFIX (2026-09-08, crash confirmed via backtrace, not guessed):
    // zbar::ImageScanner::get_config(ZBAR_PDF417, ...) segfaults inside
    // libzbar itself in this build (0.23.93) — reproduced in isolation,
    // every OTHER symbology's get_config call succeeds (rc=0) but PDF417's
    // does not. applyCurrentScannerConfigTo() needs PDF417's current
    // enable state to replicate onto worker-thread scanners, but can't
    // safely ask zbar for it — tracked here instead, mirroring what
    // setPDF417Enabled() sets on scanner_ directly, so it can be read back
    // without ever calling the crashing get_config path.
    bool pdf417_enabled_ = true;
    BarcodePolarity polarity_ = BarcodePolarity::ANY;
    bool downsampling_enabled_ = false;
    int  timeout_ms_ = 120000;   // see models/code_detection_params.h's own comment on algorithmTimeoutMs -- was 5000, confirmed too short on real hardware for a large multi-code image
    int  max_total_codes_ = 2;   // BUGFIX: was a hardcoded literal ">= 2" scattered across detect() — see setMaxTotalCodes()

    // Core detection methods with offset support
    cv::Mat preprocessImage(const cv::Mat& image);
    std::vector<BarcodeResult> scanWithZBar(const cv::Mat& image, int x_offset = 0, int y_offset = 0);
    std::vector<BarcodeResult> detectQRWithOpenCV(const cv::Mat& image, int x_offset = 0, int y_offset = 0);
    void removeDuplicates(std::vector<BarcodeResult>& results);
    int countUniqueCodes(const std::vector<BarcodeResult>& results);

    // PARALLEL DECODE (2026-09-08): overloads that take an EXTERNAL scanner /
    // QR detector instead of touching the shared scanner_/qr_detector_
    // members. zbar::ImageScanner and cv::QRCodeDetector both carry mutable
    // internal decode state — calling scanWithZBar()/detectQRWithOpenCV()
    // (the member-using versions above) from more than one thread on the
    // same BarcodeDetector would be a genuine data race (corrupted results
    // or a crash, not just a slowdown). These overloads let
    // decodeCandidateRegions() give each worker thread its OWN scanner/
    // detector (see cloneScannerConfig()) so candidates can decode in
    // parallel with zero shared mutable state during the parallel section.
    // The single-threaded call sites (Phase 1/2, still serial) keep using
    // the member-based overloads above unchanged.
    std::vector<BarcodeResult> scanWithZBar(const cv::Mat& image, int x_offset, int y_offset,
                                              zbar::ImageScanner& scanner);
    std::vector<BarcodeResult> detectQRWithOpenCV(const cv::Mat& image, int x_offset, int y_offset,
                                                    cv::QRCodeDetector& qr);
    // Creates a NEW, independent ImageScanner replicating scanner_'s CURRENT
    // per-symbology enable state (queried via get_config, so it reflects
    // whatever setEnabledOneDTypes()/setQREnabled() most recently set for
    // THIS run, not just initialize()'s defaults) plus the same X/Y density
    // config. Safe to call from the main thread only (reads scanner_, which
    // nothing is concurrently writing to during Phase 3).
    //
    // BUGFIX (2026-09-08, caught before shipping, not after): zbar's
    // ImageScanner has a user-declared destructor (it calls
    // zbar_image_scanner_destroy on a raw zbar_image_scanner_t*) with no
    // user-declared copy or move constructor -- per standard C++ rules, a
    // user-declared destructor suppresses the IMPLICIT move constructor,
    // but the implicit (shallow) COPY constructor still exists. Returning
    // an ImageScanner BY VALUE and pushing it into a std::vector would
    // therefore copy the raw internal pointer, not the scanner itself --
    // the temporary's destructor then frees that pointer, leaving every
    // "cloned" scanner in the vector pointing at already-freed memory. A
    // real use-after-free, not a style nitpick: it would have manifested
    // as silently wrong or crashing decodes on real hardware, exactly the
    // accuracy risk this whole change was supposed to avoid. Changed to
    // configure an EXISTING scanner in place (by reference) instead of
    // returning one by value -- callers own their own instance (e.g. via
    // std::make_unique) and never copy or move it.
    void applyCurrentScannerConfigTo(zbar::ImageScanner& target);

    // ADAPTATION 4: candidate-driven decode, replaces the old Phase 3 grid.
    // Decodes only the crops CodeRegionProposer flagged, trying the same
    // variant escalation the grid used per-cell (raw -> binary -> 2x
    // upscale+binary) but now scoped to real candidates instead of every
    // grid cell. Returns true if it ran (i.e. found >=1 candidate) so the
    // caller knows whether the old grid fallback is warranted.
    //
    // PERF FIX (2026-09-08): candidates and locElapsedMs are now passed in
    // by the caller instead of computed here — localization
    // (CodeRegionProposer::proposeRegions) is independent, read-only work
    // on the same `gray` image that DataMatrix detection also runs on, so
    // detect() now launches it on its own thread BEFORE the DataMatrix
    // call instead of after, overlapping the two instead of paying both
    // in sequence. This method just decodes whatever candidates it's
    // handed — same escalation logic as always, unaffected by where
    // those candidates came from.
    bool decodeCandidateRegions(const cv::Mat& gray, const cv::Mat& image,
                                 std::vector<CodeRegionProposer::Candidate> candidates,
                                 long locElapsedMs,
                                 std::vector<BarcodeResult>& all_results,
                                 const std::function<bool()>& timedOut);
    // PARALLEL DECODE (2026-09-08): the actual per-candidate escalation
    // (raw -> binary -> upscale -> sharpen x2 -> QR last-resort), extracted
    // out of decodeCandidateRegions()'s loop body so it can run on a worker
    // thread. Every line of decode logic is IDENTICAL to what was inline
    // before -- this refactor changes WHERE it runs, never WHAT it does,
    // which is how "parallel, zero accuracy change" is actually enforced:
    // same escalation order, same thresholds, same fallbacks, just against
    // a thread-local scanner/qr instead of the shared members. Writes into
    // localResults (never the shared all_results — merged by the caller
    // only after every worker has finished) and appends its debug line (if
    // debug_mode_) to logOut instead of printing directly, so concurrent
    // workers' output can't interleave into garbled console text.
    void decodeOneCandidate(const CodeRegionProposer::Candidate& cand,
                             const cv::Mat& gray, const cv::Mat& image,
                             zbar::ImageScanner& scanner, cv::QRCodeDetector& qr,
                             std::vector<BarcodeResult>& localResults,
                             std::ostringstream& logOut);
    // Old grid-scan path, kept as a fallback ONLY for the case
    // CodeRegionProposer finds zero candidates at all (e.g. pathologically
    // low-contrast frame the gradient map can't pick anything out of) --
    // not run in the normal case, see decodeCandidateRegions() call site.
    void decodeGridFallback(const cv::Mat& gray, const cv::Mat& image,
                             std::vector<BarcodeResult>& all_results,
                             const std::function<bool()>& timedOut);

    // BUGFIX (UPC-A / EAN-13 zbar dependency quirk): zbar's UPC-A decoder is
    // implemented as a conversion layer on top of its EAN-13 decoder, not a
    // fully independent symbology — enabling ZBAR_UPCA without also enabling
    // ZBAR_EAN13 means the EAN-13 pass that UPC-A decode depends on never
    // runs, so UPC-A silently decodes nothing at all (this is a documented
    // zbar behavior, not specific to this integration). setEnabledOneDTypes()
    // auto-enables EAN13 internally whenever UPCA is requested, and this flag
    // records whether that EAN13 enable was purely a dependency (user never
    // actually checked "EAN13" themselves) so scanWithZBar() can filter
    // EAN-13-typed results back out afterward — otherwise checking only
    // "UPC-A" would start silently returning EAN-13 results too.
    bool ean13_is_upca_dependency_only_ = false;

    // BUGFIX (polarity restriction): zbar decodes intensity edge
    // transitions regardless of direction — scanning grayscale/binary/
    // inverted variants doesn't stop it from finding a code of the
    // "wrong" polarity, it just gives it more chances to find any code.
    // Genuine polarity restriction requires classifying each DECODED
    // result after the fact by sampling actual pixel intensities, then
    // dropping mismatches. Returns BarcodePolarity::ANY if the quiet zone
    // can't be sampled reliably (e.g. bounding box touches the crop edge)
    // — callers should treat ANY as "inconclusive, don't filter" rather
    // than a real match, since a false rejection is worse than an
    // occasional pass-through here.
    BarcodePolarity classifyPolarity(const cv::Mat& gray, const cv::Rect& bbox) const;
    void saveDebugImage(const cv::Mat& image, const std::string& suffix);

    // Compatibility methods
    cv::Mat enhanceContrast(const cv::Mat& image);
    cv::Mat adaptivePreprocess(const cv::Mat& image);
    std::vector<cv::Mat> preprocessMultiScale(const cv::Mat& image);
    std::vector<BarcodeResult> detectWithZBar(const cv::Mat& image);
    std::vector<BarcodeResult> detectMultiScale(const cv::Mat& image);
    std::vector<BarcodeResult> detectByRegions(const cv::Mat& image);
};

#endif

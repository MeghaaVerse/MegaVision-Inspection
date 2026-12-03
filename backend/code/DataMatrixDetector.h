// datamatrix_detector.h - Data Matrix Detection Module
#ifndef DATAMATRIX_DETECTOR_H
#define DATAMATRIX_DETECTOR_H

/*  PORTED FROM: user-supplied datamatrix_detector.h, unchanged. No thread-
 *  safety issue lived in this file itself — the bug was BarcodeDetector.cpp
 *  holding a function-local `static DataMatrixDetector`, fixed by making it
 *  a member instead (see barcode_detector.h's banner comment, adaptation 2).
 *  This class is safe to use as a per-BarcodeDetector-instance member as-is.
 */

#include <opencv2/opencv.hpp>
#include <dmtx.h>
#include <string>
#include <vector>
#include <algorithm>

// Use same BarcodeResult structure for consistency
struct DataMatrixResult {
    std::string type;              // "Data Matrix"
    std::string data;              // Decoded data
    std::vector<cv::Point> polygon; // Corner points
    cv::Rect boundingBox;          // Bounding rectangle
    double confidence;             // Detection confidence
};

class DataMatrixDetector {
public:
    DataMatrixDetector();
    ~DataMatrixDetector();

    // Detect Data Matrix codes in image; returns within timeout_ms_ of scanning
    std::vector<DataMatrixResult> detect(const cv::Mat& image, int x_offset = 0, int y_offset = 0);
    // Configuration
    void setDebugMode(bool debug) { debug_mode_ = debug; }
    void setTimeout(int ms) { timeout_ms_ = ms; }
    void setMinSize(int size) { min_size_ = size; }
    void setMaxSize(int size) { max_size_ = size; }

    // BUGFIX: MAX_CODES was a hardcoded local const (5) inside detect() —
    // fine for a typical part with a couple DataMatrix codes, but silently
    // caps a busy multi-code image regardless of what the user's 2D Code
    // Number setting actually asked for. Now configurable; ZbarDmtxCodeEngine
    // sets it from CodeDetectionParams::twoDCodeNumber.
    void setMaxCodes(int maxCodes) { max_codes_ = std::max(1, maxCodes); }

private:
    bool debug_mode_;
    int timeout_ms_;
    int min_size_;
    int max_size_;
    int max_codes_ = 5;   // BUGFIX: was a hardcoded local const inside detect() — see setMaxCodes()

    // Preprocessing for Data Matrix
    cv::Mat preprocessForDataMatrix(const cv::Mat& image);
    void saveDebugImage(const cv::Mat& image, const std::string& suffix);

    // BUGFIX (2026-09-07, confirmed on real hardware): the original scan
    // loop's timeout_ms_ check only runs BETWEEN calls to
    // dmtxRegionFindNext() -- but that single library call is where all
    // the time actually goes. Confirmed directly: with timeout_ms_ at
    // its default 30ms, one detect() call on a real 3061x1891 frame with
    // NO DataMatrix codes present took 57+ SECONDS, because the blocking
    // call itself never returned in time for the check to fire.
    //
    // VIZBOT CHANGE (2026-09-17, user-approved): the fixture_tool fix ran
    // this on a detached thread and stopped WAITING after 80 ms. That bounded
    // the caller but not the scan -- each abandoned scan kept a core busy
    // for up to ~35 s, so repeated triggers piled them up (8 triggers: 2.8 s
    // -> 6.4 s) -- and the loop also discarded any region found after 30 ms
    // WITHOUT decoding it, which is why no real DataMatrix ever read
    // (dm2.jpg's is found at 63 ms, datamatrix.jpeg's at 513 ms). Now the
    // deadline goes INTO dmtxRegionFindNext(), which libdmtx does honour
    // mid-scan, so the call itself ends on time with nothing left running,
    // and every region found before it is decoded. timeout_ms_ is that
    // deadline (1000 ms).
    std::vector<DataMatrixResult> detectBlocking(const cv::Mat& image, int x_offset, int y_offset);
};

#endif // DATAMATRIX_DETECTOR_H

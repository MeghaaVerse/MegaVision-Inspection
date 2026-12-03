#ifndef CODE_REGION_PROPOSER_H
#define CODE_REGION_PROPOSER_H

#include <opencv2/opencv.hpp>
#include <vector>

/*  code_region_proposer.h
 *  ─────────────────────────────────────────────────────────────────────────
 *  NEW MODULE (not a port). Replaces barcode_detector.cpp's Phase 3 grid
 *  scan for multi-code scenes.
 *
 *  WHY THIS EXISTS: the grid found codes by brute-force decode-attempt
 *  coverage — every cell, multiple variants, two full passes — so its cost
 *  scaled with grid cell count x variants x passes, not with how many real
 *  codes are in the image (16.9s -> 25.1s in sandbox just for the
 *  checkerboard pass). This class inverts the order: find WHERE codes
 *  probably are FIRST using cheap image processing (no zbar/libdmtx calls),
 *  THEN hand only those candidate crops to the existing decode pipeline.
 *
 *  TECHNIQUE — REVISED after real-image testing (see below): NOT gradient
 *  magnitude. An earlier version of this file used gradient magnitude
 *  (Scharr |Gx|+|Gy|, blurred, thresholded) on the theory that both 1D and
 *  2D codes have locally dense high-magnitude gradients. Tested directly
 *  against a real 12-meter multi-code image and it FAILED outright — the
 *  meter housings' own seams and terminal-block screws are just as
 *  gradient-dense as the barcode, so the whole tray merged into one giant
 *  blob (confirmed via debug mask output, not assumed).
 *
 *  What actually separates a barcode from those confounders is LOCAL
 *  INTENSITY VARIANCE at a small window sized to the bar pitch: a barcode's
 *  bars alternate at a fixed tight pitch, so every ~7px window across the
 *  whole label straddles a black/white transition -- variance is high and
 *  SOLID over the entire label. A screw terminal or a housing seam only has
 *  high variance right at its own thin (1-2px) edge; most of its area is
 *  flat metal or flat plastic, low variance. After Otsu-thresholding that
 *  variance map, a deliberately large morphological OPEN erodes away the
 *  thin, sparse edge-traces (screws, seams) while a solid multi-pixel-wide
 *  barcode blob survives; a smaller CLOSE afterward re-solidifies it for
 *  clean connected-component extraction.
 *
 *  VALIDATED 2026-09-07 against a real 4024x3036 (12MP) test image, 3x4
 *  grid of DDZY102-Z meters, one Code128 barcode per meter (physically
 *  rotated 90 deg -- bars read top-to-bottom, not left-to-right; this
 *  technique is orientation-agnostic since variance doesn't care about
 *  edge direction, unlike a directional gradient-difference approach would
 *  have been). Result: 12/12 correct, 0 false positives, at
 *  analysisMaxDim=2400. See timing note below.
 *
 *  TIMING — measured, not estimated: localization at analysisMaxDim=2400
 *  (this file's default) took ~120-190ms in a compiled-OpenCV sandbox test
 *  against the real 12MP image above. This project's own established
 *  sandbox-to-Pi gap (up to ~3x for pixel-wise ops) puts real Raspberry Pi
 *  4 hardware at a realistic ~250-500ms for localization alone. That is
 *  NOT under the original 50ms target -- confirmed by direct measurement,
 *  not assumed. Rohit reviewed this trade-off directly (lower resolution
 *  hits 50ms but loses codes entirely below ~1200px) and chose accuracy:
 *  analysisMaxDim=2400 is a deliberate choice, not a placeholder pending
 *  further tuning. Total pipeline time is this localization cost PLUS
 *  decode time for however many real candidates are found (typically much
 *  less than the old grid's brute-force decode cost, since decode now
 *  only runs on real candidates instead of every grid cell) -- still
 *  expected to be dramatically faster overall than the old grid's 25s+,
 *  just not sub-50ms end-to-end.
 *
 *  This class makes NO claim about WHAT a candidate is (1D vs QR vs
 *  DataMatrix) -- that classification is left entirely to the existing
 *  decode step (scanWithZBar / dmtx / OpenCV QR), which already tries
 *  every engine per crop and reports the matched symbology.
 */
// NOTE: deliberately NOT nested inside CodeRegionProposer. A nested struct's
// default member initializers aren't valid to use in a default *function*
// argument declared earlier in the SAME enclosing class -- the enclosing
// class is still incomplete at that point (confirmed via compile error
// during development). Top-level structs sidestep the ordering problem.
struct CodeRegionProposalParams {
    // Longest side the image is downscaled to for the analysis pass --
    // decode later still crops from the FULL-res image via the scale
    // factor computed internally.
    //
    // VALIDATED 2026-09-07: 2400 is the measured sweet spot on the real
    // 12MP test image -- gives 12/12 correct with 0 false positives.
    // Sweeping this value directly against that image: 900px found ZERO
    // candidates (bar pitch destroyed by downscale -- there is a hard
    // floor below which the signal this technique depends on simply
    // doesn't exist, not a tuning shortfall); 1200px found 7/12; 1800px
    // found all 12 plus 1 false positive; 2400px found exactly 12/12
    // clean; going higher (4024, i.e. no downscale) still found 12/12 but
    // cost 1650ms for no accuracy gain. Don't lower this to chase speed
    // without re-testing against a real image -- the failure mode below
    // ~1200px is total (zero detections), not graceful degradation.
    int analysisMaxDim = 2400;

    // Local-variance window size (box-filter width used for both the mean
    // and mean-of-squares pass that variance is computed from). Sized to
    // the real bar pitch, not guessed -- VALIDATED at 7px against the real
    // test image's barcodes at analysisMaxDim=2400 scale.
    int varianceWindow = 7;

    // Morphological OPEN kernel (square) applied to the thresholded
    // variance mask -- this is what erodes away thin screw/seam edge
    // traces while a solid barcode blob survives. VALIDATED at 23:
    // smaller values (11-19) let screw-terminal and housing-seam traces
    // survive as extra false-positive candidates on the real test image
    // (13-26 candidates instead of 12, confirmed by direct sweep); 23 was
    // the first value that cleanly isolated exactly the 12 real barcodes.
    int openKernel = 23;

    // Morphological CLOSE kernel (square) applied after the open, to
    // re-solidify the barcode blob into one clean connected component.
    // VALIDATED at 9 alongside the above.
    int closeKernel = 9;

    // Connected-component area filter, as a fraction of the ANALYSIS
    // image's area (not full-res) -- filters both sensor-noise specks
    // (min) and any oversized merged blob a bad frame might still produce
    // (max), without hardcoding an absolute pixel count that would break
    // if analysisMaxDim changes. VALIDATED range from the real test image.
    double minAreaFraction = 0.0003;
    double maxAreaFraction = 0.01;

    // Padding added around each candidate box before handing it to the
    // decoder, as a fraction of the box's own size -- codes need their
    // full quiet zone; see barcode_detector.cpp's own crop-boundary-
    // clipping finding for why this must be generous (a clipped crop can
    // never decode regardless of upscaling).
    double paddingFraction = 0.25;

    // BUGFIX v2 (2026-09-08, confirmed on real hardware AND against the
    // actual source image directly): minPaddingPx=80 (the first attempt)
    // was STILL not enough -- the same physical candidate failed again on
    // the next real log. Rather than guess a third padding value blind,
    // tested directly against the exact real image: cropped the failing
    // candidate with increasing amounts of extra padding and ran it
    // through the real decode escalation. Result: decode succeeds at
    // +40px beyond the old minPaddingPx=80 box, i.e. ~120px total is the
    // actual requirement, not 80. Raised to 130 for a small safety
    // margin. (Also confirmed while testing this: the missing code
    // decodes fine at the FIRST sharpening strength, amount=1.5 -- the
    // amount=2.0 second attempt added earlier was addressing a real but
    // DIFFERENT candidate; this one was a pure crop-sizing problem the
    // whole time, not a sharpening-strength problem.)
    int minPaddingPx = 130;

    // Nearby/overlapping candidate boxes get merged into their union --
    // relevant mainly for 2D codes whose finder pattern and data region
    // could separate into different components. Not exercised by the 1D
    // barcode validation above (each candidate was already one clean
    // component) -- kept as a safety net, not itself validated yet.
    double mergeDistanceFraction = 0.5; // relative to the smaller box's own size
};

struct CodeRegionCandidate {
    cv::Rect box; // in ORIGINAL (full-res) image coordinates, already padded
};

class CodeRegionProposer {
public:
    using Params = CodeRegionProposalParams;
    using Candidate = CodeRegionCandidate;

    // grayFullRes: full-resolution grayscale input (same convention as
    // BarcodeDetector::preprocessImage's output — caller does the
    // cvtColor once, this class never touches color).
    static std::vector<Candidate> proposeRegions(const cv::Mat& grayFullRes,
                                                   const Params& params = Params());

private:
    static std::vector<cv::Rect> mergeOverlapping(std::vector<cv::Rect> boxes,
                                                     double mergeDistanceFraction);
};

#endif

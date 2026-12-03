#ifndef ZXING_SUPPLEMENTAL_ENGINE_H
#define ZXING_SUPPLEMENTAL_ENGINE_H

/*  zxing_supplemental_engine.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  ZXingSupplementalEngine — decodes ONLY Aztec Code and MaxiCode, via
 *  ZXing-C++ (github.com/zxing-cpp/zxing-cpp).
 *
 *  Why this exists as a SEPARATE engine instead of replacing zbar/libdmtx:
 *  I checked the actual zbar.h header shipped by Ubuntu's libzbar-dev
 *  (0.23.93-4build3) — its zbar_symbol_type_e enum has entries for every
 *  1D type, QR, and PDF417 (ZBAR_PDF417, since 0.6), but NO Aztec or
 *  MaxiCode entry exists at all. libdmtx only ever does DataMatrix. Neither
 *  library can decode these two formats under any configuration — this
 *  isn't a settings gap, it's a hard capability ceiling. ZXing-C++ is the
 *  one viable option that covers both formats (Aztec Code, primarily used
 *  for transit/boarding passes; MaxiCode, primarily used by UPS package
 *  tracking) in a single library.
 *
 *  Kept deliberately narrow — this engine is NEVER asked to decode QR,
 *  DataMatrix, PDF417, or any 1D type, even though ZXing-C++ could do all
 *  of those too. zbar/libdmtx remain the primary path for everything they
 *  already handle correctly (per the multi-phase adaptive scan in
 *  barcode_detector.cpp), so ZXingSupplementalEngine's surface area stays
 *  small and its failure mode stays isolated: if ZXing-C++ isn't built/
 *  linked, only Aztec/MaxiCode support is lost, nothing else regresses.
 *
 *  ── BUILD REQUIREMENT — NOT YET VERIFIED IN A REAL BUILD ────────────────
 *  This integration was written against ZXing-C++'s documented C++ API
 *  (ReadBarcode.h — ImageView / ReadBarcodes() / DecodeHints), matching the
 *  stable 2.x API surface. I do not have a Qt/OpenCV/zbar/dmtx/zxing-cpp
 *  toolchain available to compile-verify this specific file, unlike the
 *  zbar/libdmtx code which was built directly from your own working files.
 *  If your zxing-cpp version's API differs (older 1.x releases use a
 *  different class layout), check zxing-cpp's own README/examples and
 *  adjust the calls in the .cpp accordingly — the CodeRegionResult
 *  conversion logic (position -> minAreaRect -> RotatedROI) will still be
 *  correct regardless of exactly which ZXing API version you land on.
 *
 *  INSTALL (not available via apt under a usable version — see the
 *  architecture doc's earlier decoder-library discussion for why; apt's
 *  libzxing-dev 2.2.1-3 is the old, largely unmaintained fork with no
 *  Aztec/MaxiCode support either):
 *
 *      git clone https://github.com/zxing-cpp/zxing-cpp.git
 *      cd zxing-cpp && mkdir build && cd build
 *      cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
 *      make -j$(nproc)
 *      sudo make install     # installs libZXing.so + headers under /usr/local
 *
 *  ocr_tool.pro additions:
 *      INCLUDEPATH += /usr/local/include
 *      LIBS += -L/usr/local/lib -lZXing
 *      (adjust paths if you installed to a non-default prefix)
 */

#include <opencv2/core.hpp>
#include <vector>

#include "CodeDetectionResult.h"   // CodeRegionResult

class ZXingSupplementalEngine
{
public:
    ZXingSupplementalEngine() = default;

    // No heavyweight state to set up — ZXing-C++'s ReadBarcodes() is a
    // stateless free function per call. Kept as a method for symmetry with
    // CodeEngineBase's initialize()/decode() shape and in case a future
    // ZXing-C++ version introduces reusable reader state worth caching.
    bool initialize() { return true; }

    // Decodes ONLY the formats requested —
    // if all are false, returns immediately without touching ZXing-C++ at
    // all (so there's zero overhead when neither type is checked in the UI).
    std::vector<CodeRegionResult> decode(const cv::Mat &roiCrop,
                                          bool aztecEnabled,
                                          bool maxicodeEnabled,
                                          bool pdf417Enabled,
                                          int timeoutMs) const;
};

#endif // ZXING_SUPPLEMENTAL_ENGINE_H

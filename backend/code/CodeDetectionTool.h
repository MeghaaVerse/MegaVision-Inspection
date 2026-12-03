#ifndef VIZBOT_VISION_CODE_DETECTION_TOOL_H
#define VIZBOT_VISION_CODE_DETECTION_TOOL_H

#pragma once

/*  CodeDetectionTool -- 1D / 2D code reading over one or more taught ROIs.
 *  ---------------------------------------------------------------------------
 *  Ported from fixture_tool/tools/code_detection_tool.{h,cpp}. The decoding
 *  pipeline is the donor's:
 *
 *      per area -> crop -> engine decode -> per-category cap -> filter rule
 *      -> sort -> judge -> roll-up -> overlay
 *
 *  The same two changes the OCR port made, for the same reasons:
 *
 *  ---- 1. It no longer owns a fixture ---------------------------------------
 *
 *  The donor holds a FixtureEngine and calls findTemplate() itself on every
 *  frame. Here the fixture is a SEPARATE feature that runs once per frame
 *  before any consumer, and this tool only READS the published transform:
 *
 *      FixtureTransform t = fixture_binding::transformOf(ftri);
 *      cv::RotatedRect  now = FixtureLocator::transformRotatedRect(t, taught);
 *
 *  run() therefore takes a transform it is GIVEN -- it never searches. An
 *  identity transform means "read at the taught position", so fixture on and
 *  fixture off are one code path.
 *
 *  ---- 2. It extracts rectified patches instead of warping the frame --------
 *
 *  extractRectifiedPatchEx() (vision/RectifiedPatch.h) crops a small padded
 *  bounding box and warps only that, and hands back the patch->frame mapping --
 *  which is what puts each decoded code's box back on the overlay. The donor
 *  instead added the crop's top-left corner to the code's coordinates, which is
 *  only correct while the ROI is axis-aligned; a rotated detection area drew
 *  its boxes in the wrong place.
 *
 *  ---- What is NOT here ----------------------------------------------------
 *
 *  No polar unwrap and no preprocessing panel: the donor has neither for code
 *  detection (its DetectionAreaPanel hides the OCR extras for code projects),
 *  and zbar/libdmtx do their own binarisation across several passes.
 */

#include <memory>
#include <mutex>

#include "../fixture/FixtureLocator.h"
#include "SourceFrame.h"
#include "CodeDetectionParams.h"
#include "CodeDetectionResult.h"
#include "CodeEngineBase.h"
#include "CodeFilter.h"

class CodeDetectionTool
{
public:
    CodeDetectionTool();
    ~CodeDetectionTool() = default;

    QString toolType()    const { return QStringLiteral("code_detection_tool"); }
    QString displayName() const { return QStringLiteral("Code Detection Tool"); }

    /*
     * Load the decoding engine. Safe to call every frame: it re-initialises
     * only when the engine selection actually changed, and a failed load is not
     * retried for a few seconds (same throttle as OcrTool).
     */
    bool initialize();
    bool isInitialized() const { return m_initialized; }

    // Why initialize() last failed, for the operator-facing result string.
    QString lastError() const;

    bool        deserializeParams(const QJsonObject &obj);
    QJsonObject serializeParams() const;

    const CodeDetectionParams &params() const { return m_params; }
    void setParams(const CodeDetectionParams &p);

    /*
     * Read every detection area on this frame. `t` is the transform the CALLER
     * obtained from fixture_binding::transformOf(); pass identity for "no
     * fixture". Caller owns the returned result.
     */
    /*
     * `source`, when given, is the full-resolution original that `image` was
     * shrunk from (vision/SourceFrame.h). Each area's pixels are then read from
     * the original -- the standalone tool decodes a photo at its own size, and
     * small codes do not survive the shrink -- and every result is mapped back
     * into `image` coordinates, so areas, overlay and results are unchanged.
     */
    CodeDetectionResult* run(const cv::Mat &image,
                             const FixtureTransform &t,
                             cv::Mat &overlay,
                             const source_frame::Source *source = nullptr);

    /*
     * The donor's Sort Type, applied to the surviving codes:
     *   0 X asc, 1 X desc, 2 Y asc, 3 Y desc, 4 score asc, 5 score desc,
     *   6 angle asc, 7 angle desc, 8 detection-area order.
     * Public and static so the ordering is testable without an engine -- and it
     * needed implementing: the donor declares sortType and never reads it.
     */
    static void sortRegions(std::vector<CodeRegionResult> &regions, int sortType);

    /*
     * What happened in ONE detection area, so the overlay can say it. Without
     * this the overlay only knew about codes that survived, and an area that
     * decoded nothing -- or whose codes the filter rejected -- drew no box and
     * no reason at all, which reads as "the filter is broken" when the truth is
     * "the area does not cover the code".
     */
    struct AreaReadout {
        RotatedROI area;          // where it was read, in frame coordinates
        bool unreadable = false;  // outside the image / degenerate
        int  decoded  = 0;        // symbols the engine returned
        int  capped   = 0;        // dropped by the per-area code number
        int  filtered = 0;        // dropped by the filter rule
        int  kept     = 0;        // reported
    };

    // VisionInspectionWizard: what each area produced on the last run(), so a
    // caller that draws the overlay itself (in another coordinate system) can
    // still say why an area kept no code.
    const std::vector<AreaReadout> &lastReadouts() const { return m_lastReadouts; }


private:
    CodeDetectionParams        m_params;
    mutable std::mutex         m_paramsMutex;

    std::unique_ptr<CodeEngineBase> m_engine;
    CodeFilterProcessor             m_codeFilter;
    bool                            m_initialized = false;

    // What m_engine was built from, so initialize() can skip a no-op reload.
    QString m_loadedEngineType;
    std::vector<AreaReadout> m_lastReadouts;   // VisionInspectionWizard: see lastReadouts()
    QString m_lastError;

    // A failed load is not retried for the same configuration until a few
    // seconds have passed -- see initialize().
    QString m_failedKey;
    qint64  m_failedAtMs = 0;

    bool judgeAll(const std::vector<CodeRegionResult> &survivingRegions,
                  const CodeDetectionParams           &p,
                  float                               &similarityOut) const;

    void drawOverlayOnMat(cv::Mat &overlay, const CodeDetectionResult &result,
                          const std::vector<AreaReadout> &areas) const;

    static void rollUp(CodeDetectionResult &result, const CodeDetectionParams &p);
};

#endif // VIZBOT_VISION_CODE_DETECTION_TOOL_H

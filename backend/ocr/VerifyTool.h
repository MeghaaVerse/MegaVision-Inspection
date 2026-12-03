#ifndef VIZBOT_OCR_VERIFY_TOOL_H
#define VIZBOT_OCR_VERIFY_TOOL_H

/*  VerifyTool — the OCR Tool feature's own tool class.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Separate from OcrTool on purpose. OcrTool is the released reader and is
 *  byte-identical to the commit before this work; putting a second read path
 *  inside it is what made the released feature conditional in the first place.
 *
 *  This owns: the engine it needs (with the recognition grid retained, which
 *  the released reader never asks for), the recipe's font library and the
 *  classifier over it, and one call into readpipe::run() -- the same function
 *  the Evaluate tab uses, so what an engineer measures offline is what the
 *  machine does.
 *
 *  IT CANNOT PASS A PART ON ITS OWN. Every PASS comes from verify::judge, which
 *  refuses an uncalibrated recipe, and from VerifyToolParams::mayProduceVerdict,
 *  which is the single place that question is answered.
 */

#include "ReadPipeline.h"
#include "VerifyToolParams.h"
#include "VerifyToolResult.h"

#include <QString>

#include <functional>
#include <memory>

class OcrEngineBase;
namespace fontlib { class Library; }
namespace charclass { class Classifier; }

class VerifyTool
{
public:
    VerifyTool();
    ~VerifyTool();

    VerifyTool(const VerifyTool&) = delete;
    VerifyTool& operator=(const VerifyTool&) = delete;

    /* Where the models live. Defaults to the service's own model directory. */
    void setModelDir(const QString &dir);
    void setParams(const VerifyToolParams &params);
    const VerifyToolParams &params() const { return m_params; }

    bool initialize();
    bool isInitialized() const { return m_initialized; }
    QString lastError() const { return m_error; }

    /*
     * Read and judge one frame.
     *
     * `patchBgr` is the rectified region -- already upright and fixture
     * corrected by the caller, as the released tool's patch is. `runtimeString`
     * is an expected string supplied by a PLC for this part only; it overrides
     * the recipe's list and is never written back.
     */
    /*
     * `sourceFrameArea` is the area of the FRAME the patch was cut from.
     *
     * The read pipeline's size guards refuse a region that is a picture rather
     * than a marking, and they judge that as a fraction of the frame. The
     * patch handed in here is already cropped, so without this the region is
     * always 100% of what the pipeline can see and every bypass read was
     * refused as too large -- however tight the operator's box was. Zero keeps
     * the old behaviour for a caller that has no frame to speak of.
     */
    VerifyToolResult run(const cv::Mat &patchBgr,
                         const QString &runtimeString = QString(),
                         double sourceFrameArea = 0.0);

    /* The frame with the region, the chosen row, every character box and its
     * status drawn. Separate from run() so a caller can skip it. */
    /*
     * `toFrame` maps a point in PATCH coordinates to the frame.
     *
     * Not an origin to add. The patch was rectified -- rotated upright before
     * reading -- so going back is a rotation and a translation, and adding the
     * patch's corner alone drew every box beside the marking instead of on it,
     * further out the more the ROI was turned. The caller that made the patch
     * already owns the exact inverse; it passes it in rather than having this
     * code re-derive one that has to be kept in step.
     */
    using ToFrame = std::function<cv::Point(const cv::Point2f &)>;
    void drawOverlay(cv::Mat &overlay, const VerifyToolResult &result,
                     const ToFrame &toFrame) const;

private:
    /* Rebuilt when the recipe names a different library, or when the library's
     * own content hash changes -- which is what makes a calibration bound to
     * that hash stop applying. */
    void refreshClassifier();

    VerifyToolParams m_params;
    QString m_modelDir;
    QString m_error;
    bool m_initialized = false;

    std::unique_ptr<OcrEngineBase> m_engine;
    std::unique_ptr<fontlib::Library> m_library;
    std::unique_ptr<charclass::Classifier> m_classifier;
    QString m_libraryDir, m_libraryHash;
    /*
     * The median size of the TAUGHT crops.
     *
     * The taught-font match compares a normalised bitmap of the cell against
     * the taught ones. On a marking whose background is as strong as the
     * stroke -- a one-pixel etch on polished metal is exactly that -- the
     * bitmap is dominated by how much of the region is plain part rather than
     * character. Measured here: reading the SAME character at a region 30 px
     * shorter than the taught one dropped the match from 1.00 to 0.35, which
     * is a refusal and looks to an operator like a bad part.
     *
     * The region is therefore part of the recipe, and a region that has moved
     * since teaching is REPORTED rather than silently failing every part.
     */
    cv::Rect m_taughtRoi;
};

#endif // VIZBOT_OCR_VERIFY_TOOL_H

#ifndef OPENVINO_OCR_ENGINE_H
#define OPENVINO_OCR_ENGINE_H

/*  openvino_ocr_engine.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  OpenvinoOcrEngine — OcrEngineBase implementation using the OpenVINO
 *  Runtime (ov::Core / ov::CompiledModel / ov::InferRequest).
 *
 *  This is a straight port of PaddleOcrEngine with ONLY the raw inference
 *  call swapped: Ort::Session::Run() -> ov::InferRequest::infer().
 *  Every pre/post-processing helper (resizeForDet, threshMap, boxScoreFast,
 *  unclip, boxesFromBitmap, decodeDetOutput, prepareRecInput, CTC decode,
 *  getRotatedCrop, preprocessImage) is copied verbatim from
 *  paddle_ocr_engine.cpp — same signatures, same math, same constants.
 *  Do not "improve" or restructure that logic here; any behavioural
 *  difference between the two engines should come ONLY from the backend,
 *  not from re-derived pre/post-processing.
 *
 *  Constructor takes paths to the three .xml IR files (OpenVINO expects the
 *  matching .bin to sit alongside each .xml with the same basename — this
 *  is standard ovc/ov.save_model() output, nothing to configure).
 *
 *  Threading: CPU plugin is configured with num_streams(1) and a bounded
 *  inference_num_threads at compile_model() time (see .cpp) — deliberate,
 *  not an oversight. On a 4-core Pi 4, OpenVINO's default multi-stream
 *  heuristics (tuned for many-core x86 boxes) will oversubscribe and
 *  increase single-inference latency. One stream matches the load pattern
 *  here: a single mutex-serialized inference call at a time, not
 *  independent parallel requests.
 */

#include "OcrEngineBase.h"

#include <string>
#include <vector>
#include <memory>
#include <mutex>

#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>

class OpenvinoOcrEngine : public OcrEngineBase
{
public:
    // All four paths must be set before calling initialize().
    // detXmlPath/recXmlPath/clsXmlPath point at the .xml IR files;
    // the .bin siblings are located automatically by OpenVINO.
    // Use OcrEngineFactory::create("openvino", modelDir) — it builds these
    // paths from modelDir the same way it does for "paddle_ort".
    OpenvinoOcrEngine(const std::string &detXmlPath,
                      const std::string &recXmlPath,
                      const std::string &clsXmlPath,
                      const std::string &charDictPath);

    ~OpenvinoOcrEngine() override = default;

    // ── OcrEngineBase interface ───────────────────────────────────────────────
    QString      engineType()               const override;
    bool         initialize()                     override;
    OcrRawResult runOCR(const cv::Mat &image)     override;

    // ── Threshold setters (identical semantics to PaddleOcrEngine) ───────────
    void setDetThreshold     (float t) override { m_detThresh   = t; }
    void setBoxThreshold     (float t) override { m_boxThresh   = t; }
    void setRecThreshold     (float t) override { m_recThresh   = t; }
    void setClsThreshold     (float t) override { m_clsThresh   = t; }
    void setUnclipRatio      (float r) override { m_unclipRatio = r; }
    void setMaxSideLen       (int   n) override { m_maxSideLen  = n; }
    void setUseClassification(bool  b) override { m_useCls      = b; }
    void setBypassDetection  (bool  b) override { m_bypassDetection = b; }
    void setCharWhitelist(const std::string &chars) override;
    void setRetainLogits(bool on) override { m_retainLogits = on; }
    const std::vector<std::string> &charList() const override { return m_charList; }
    void setRecDynamicWidth(bool b) override { m_recDynamic = b; }
    void setRecFromOriginal(bool b) override { m_recFromOriginal = b; }

private:
    // ── Model paths ───────────────────────────────────────────────────────────
    std::string m_detXmlPath;
    std::string m_recXmlPath;
    std::string m_clsXmlPath;
    std::string m_charDictPath;

    // ── OpenVINO objects ──────────────────────────────────────────────────────
    ov::Core             m_core;
    ov::CompiledModel    m_detCompiled;
    ov::CompiledModel    m_recCompiled;
    ov::CompiledModel    m_clsCompiled;
    ov::InferRequest     m_detInfer;
    ov::InferRequest     m_recInfer;
    ov::InferRequest     m_clsInfer;
    bool                 m_clsLoaded = false;

    // Serialize all inference calls — one InferRequest object reused
    // across calls is not safe for concurrent infer() from multiple threads.
    mutable std::mutex m_mutex;

    // ── Character dictionary ──────────────────────────────────────────────────
    std::vector<std::string> m_charList;
    /*
     * Class indices the decode may choose from, built from the operator's
     * declared character set. Empty = no restriction. The CTC blank (index 0)
     * is never in here -- it is handled separately by the decode.
     */
    std::vector<int>         m_allowedIdx;
    std::string              m_charWhitelist;
    void rebuildAllowedIdx();
    bool loadCharDict(const std::string &path);

    // ── Hyperparameters (identical defaults to PaddleOcrEngine) ──────────────
    int   m_maxSideLen  = 1000;
    float m_detThresh   = 0.20f;
    float m_boxThresh   = 0.30f;
    float m_unclipRatio = 2.00f;
    float m_recThresh   = 0.30f;
    float m_clsThresh   = 0.90f;
    bool  m_useCls      = true;
    bool  m_bypassDetection = false;

    // Recognition image dimensions (fixed by model)
    bool  m_retainLogits = false;   // keep the raw T x C grid
    int   m_recImgH     = 48;
    int   m_recImgWMax  = 320;
    int   m_recImgWCap  = 4096;   // widest crop fed with dynamic width
    bool  m_recDynamic      = false;
    bool  m_recFromOriginal = false;
    int   m_clsImgH     = 48;
    int   m_clsImgW     = 192;

    // ── Detection pipeline ────────────────────────────────────────────────────
    std::vector<std::vector<cv::Point>>
        runDet(const cv::Mat &bgrImg, double &timeMs);

    cv::Mat resizeForDet(const cv::Mat &src,
                         float &scaleH, float &scaleW) const;

    std::vector<std::vector<cv::Point>>
        decodeDetOutput(const float *data, int h, int w,
                        float scaleH, float scaleW,
                        int origH, int origW) const;

    // ── DB post-processing helpers ────────────────────────────────────────────
    cv::Mat threshMap(const float *data, int h, int w) const;

    std::vector<std::vector<cv::Point>>
        boxesFromBitmap(const cv::Mat &pred, const cv::Mat &bitmap,
                        float scaleH, float scaleW,
                        int origH, int origW) const;

    float boxScoreFast(const cv::Mat &pred,
                       const std::vector<cv::Point> &box) const;

    std::vector<cv::Point>
        unclip(const std::vector<cv::Point> &box, float ratio) const;

    // ── Classification pipeline ───────────────────────────────────────────────
    int runCls(const cv::Mat &crop, float &score, double &timeMs);

    // ── Recognition pipeline ──────────────────────────────────────────────────
    std::string runRec(const cv::Mat &crop, float &score, std::vector<float> &charScores,
                       std::vector<cv::Vec2f> &charSpans,
                                       std::vector<std::string> &charRunnerUp,
                                       std::vector<float> &charRunnerUpScores,
                                       double &timeMs,
                                       std::vector<float> *outLogits = nullptr,
                                       int *outT = nullptr, int *outC = nullptr,
                                       std::vector<int> *outSteps = nullptr);
    // usedFraction returns how much of the padded canvas holds real crop
    // rather than padding -- the CTC timesteps span the whole canvas, so a
    // span has to be divided by it to become a fraction of the crop.
    cv::Mat     prepareRecInput(const cv::Mat &crop, float *usedFraction = nullptr) const;

    // ── Preprocessing ─────────────────────────────────────────────────────────
    // Identical to PaddleOcrEngine::preprocessImage — same CLAHE + sharpen.
    static cv::Mat preprocessImage(const cv::Mat &src, bool allowUpscale = true);
};

#endif // OPENVINO_OCR_ENGINE_H

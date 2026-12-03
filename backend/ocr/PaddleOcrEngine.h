#ifndef PADDLE_OCR_ENGINE_H
#define PADDLE_OCR_ENGINE_H

/*  paddle_ocr_engine.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  PaddleOcrEngine — OcrEngineBase implementation using ONNX Runtime.
 *
 *  Ported from PaddleOCROrtWrapper in ocr_barcode_feature.h/.cpp with:
 *    - Clean separation from feature-level code (no sv_func_map, no cParam)
 *    - OcrRawResult output instead of OCRResult (renamed for clarity)
 *    - Mutex moved inside this class (was external in the namespace)
 *    - Model paths injected via constructor (not hardcoded constants)
 *    - All private helpers preserved verbatim — logic unchanged
 *
 *  CUDA EP is attempted first; falls back to CPU silently if unavailable.
 *  This matches the behaviour from ocr_barcode_feature.cpp exactly.
 */

#include "OcrEngineBase.h"

#include <string>
#include <vector>
#include <memory>
#include <mutex>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

class PaddleOcrEngine : public OcrEngineBase
{
public:
    // ── Construction ──────────────────────────────────────────────────────────
    // All four paths must be set before calling initialize().
    // Use OcrEngineFactory::create() — it builds paths from modelDir.
    PaddleOcrEngine(const std::string &detOnnxPath,
                    const std::string &recOnnxPath,
                    const std::string &clsOnnxPath,
                    const std::string &charDictPath);

    ~PaddleOcrEngine() override;

    // ── OcrEngineBase interface ───────────────────────────────────────────────
    QString      engineType()               const override;
    bool         initialize()                     override;
    OcrRawResult runOCR(const cv::Mat &image)     override;

    // ── Threshold setters (override base no-ops) ──────────────────────────────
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
    std::string m_detOnnxPath;
    std::string m_recOnnxPath;
    std::string m_clsOnnxPath;
    std::string m_charDictPath;

    // ── ORT objects ───────────────────────────────────────────────────────────
    std::unique_ptr<Ort::Env>     m_env;
    std::unique_ptr<Ort::Session> m_detSession;
    std::unique_ptr<Ort::Session> m_recSession;
    std::unique_ptr<Ort::Session> m_clsSession;
    Ort::SessionOptions           m_sessionOpts;
    Ort::MemoryInfo               m_memoryInfo;
    bool                          m_onGpu = false;
    void createSessions(bool tryCuda);
    OcrRawResult runOCRLocked(const cv::Mat &image);   // caller holds m_mutex

    // Serialize all ORT calls — CUDA sessions are not thread-safe by default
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

    // ── Hyperparameters ───────────────────────────────────────────────────────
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
    // Identical to preprocess_for_ocr() in ocr_barcode_feature.cpp
    // allowUpscale=true for det mode (helps find small text), false for bypass rec
    static cv::Mat preprocessImage(const cv::Mat &src, bool allowUpscale = true);
};

#endif // PADDLE_OCR_ENGINE_H

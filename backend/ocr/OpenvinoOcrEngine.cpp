#include "OpenvinoOcrEngine.h"

#include <cstdlib>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

#include <QDebug>

using namespace cv;
using namespace std::chrono;

// ─────────────────────────────────────────────────────────────────────────────
// Construction
// ─────────────────────────────────────────────────────────────────────────────
OpenvinoOcrEngine::OpenvinoOcrEngine(const std::string &detXmlPath,
                                     const std::string &recXmlPath,
                                     const std::string &clsXmlPath,
                                     const std::string &charDictPath)
    : m_detXmlPath (detXmlPath)
    , m_recXmlPath (recXmlPath)
    , m_clsXmlPath (clsXmlPath)
    , m_charDictPath(charDictPath)
{}

// ─────────────────────────────────────────────────────────────────────────────

/*
 * Turn the declared character set into a list of class indices.
 *
 * Matching is on the dictionary's own strings, so a multi-byte entry works
 * the same as an ASCII one. A character the operator asks for that the model
 * was never trained on simply does not appear -- it cannot be produced, and
 * silently dropping it is better than failing to load.
 */
void OpenvinoOcrEngine::rebuildAllowedIdx()
{
    m_allowedIdx.clear();
    if (m_charWhitelist.empty())
        return;

    for (size_t i = 1; i < m_charList.size(); ++i)         // 0 is the blank
        if (m_charWhitelist.find(m_charList[i]) != std::string::npos)
            m_allowedIdx.push_back(static_cast<int>(i));

    qInfo() << "[OpenvinoOcrEngine] character set restricted to"
            << m_allowedIdx.size() << "of" << (m_charList.size() - 1) << "classes";
}

void OpenvinoOcrEngine::setCharWhitelist(const std::string &chars)
{
    m_charWhitelist = chars;
    rebuildAllowedIdx();
}

QString OpenvinoOcrEngine::engineType() const
{
    return QStringLiteral("openvino");
}

// ─────────────────────────────────────────────────────────────────────────────
// loadCharDict — identical to PaddleOcrEngine::loadCharDict
// ─────────────────────────────────────────────────────────────────────────────
bool OpenvinoOcrEngine::loadCharDict(const std::string &path)
{
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "[OpenvinoOcrEngine] Cannot open char dict: " << path << std::endl;
        return false;
    }
    m_charList.clear();
    m_charList.push_back("#blank#");   // CTC blank at index 0
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) m_charList.push_back(line);
    m_charList.push_back(" ");
    qDebug() << "[OpenvinoOcrEngine] Loaded" << m_charList.size() << "chars from dict.";
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// initialize
//
//  num_streams(1) + a bounded thread count is deliberate on a 4-core Pi 4 —
//  see the header comment. On the x86_64 workstation this is still a
//  reasonable default for a single mutex-serialized OCR call; raise
//  inference_num_threads if profiling on that box shows CPU underused
//  (not expected to matter there since CUDA/TensorRT carries the load).
// ─────────────────────────────────────────────────────────────────────────────
/*
 * The inference thread count, 4 unless the environment overrides it.
 *
 * Added so the cycle-time question can be MEASURED rather than argued: the
 * detector costs about 1.8 s per frame at camera geometry on a Pi 4 and that
 * dominates everything else, so whether threads help is worth knowing. The
 * default is unchanged, and nothing in the product reads this variable.
 */
static int ocrInferenceThreads()
{
    if (const char *e = std::getenv("VIZBOT_OCR_THREADS")) {
        const int n = std::atoi(e);
        if (n >= 1 && n <= 16) return n;
    }
    return 4;
}

bool OpenvinoOcrEngine::initialize()
{
    const int threads = ocrInferenceThreads();
    std::lock_guard<std::mutex> lock(m_mutex);
    try {
        m_detCompiled = m_core.compile_model(
            m_detXmlPath, "CPU",
            ov::num_streams(1),
            ov::inference_num_threads(threads));
        m_detInfer = m_detCompiled.create_infer_request();
        qDebug() << "[OpenvinoOcrEngine] Det model loaded:"
                 << QString::fromStdString(m_detXmlPath);

        {
            std::shared_ptr<ov::Model> recModel = m_core.read_model(m_recXmlPath);
            if (m_recDynamic) {
                // The IR was exported at a fixed 48x320, but the network is
                // width-agnostic (probed: width 640 -> 80 steps, 960 -> 120), so
                // give it a width range and feed each crop at its own width.
                recModel->reshape({{recModel->input().get_any_name(),
                                    ov::PartialShape{1, 3, m_recImgH,
                                                     ov::Dimension(32, m_recImgWCap)}}});
            }
            m_recCompiled = m_core.compile_model(recModel, "CPU",
                                                 ov::num_streams(1),
                                                 ov::inference_num_threads(threads));
        }
        m_recInfer = m_recCompiled.create_infer_request();
        qDebug() << "[OpenvinoOcrEngine] Rec model loaded:"
                 << QString::fromStdString(m_recXmlPath);

        if (m_useCls && !m_clsXmlPath.empty()) {
            m_clsCompiled = m_core.compile_model(
                m_clsXmlPath, "CPU",
                ov::num_streams(1),
                ov::inference_num_threads(threads));
            m_clsInfer = m_clsCompiled.create_infer_request();
            m_clsLoaded = true;
            qDebug() << "[OpenvinoOcrEngine] Cls model loaded:"
                     << QString::fromStdString(m_clsXmlPath);
        }

        if (!loadCharDict(m_charDictPath)) return false;

        m_initialized = true;
        qDebug() << "[OpenvinoOcrEngine] Ready (CPU plugin)";
        return true;

    } catch (const std::exception &e) {
        std::cerr << "[OpenvinoOcrEngine] Init error: " << e.what() << std::endl;
        return false;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// preprocessImage  — verbatim copy from PaddleOcrEngine
// ─────────────────────────────────────────────────────────────────────────────
cv::Mat OpenvinoOcrEngine::preprocessImage(const cv::Mat &src, bool allowUpscale)
{
    cv::Mat gray;
    if      (src.channels() == 1) gray = src.clone();
    else if (src.channels() == 4) cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    else                          cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    cv::Mat enhanced;
    clahe->apply(gray, enhanced);

    cv::Mat upscaled;
    if (allowUpscale && (src.cols < 400 || src.rows < 400))
        cv::resize(enhanced, upscaled, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
    else
        upscaled = enhanced;

    cv::Mat blurred, sharpened;
    cv::GaussianBlur(upscaled, blurred, cv::Size(0, 0), 1.0);
    cv::addWeighted(upscaled, 1.5, blurred, -0.5, 0.0, sharpened);

    cv::Mat out;
    cv::cvtColor(sharpened, out, cv::COLOR_GRAY2BGR);
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// resizeForDet — verbatim copy from PaddleOcrEngine
// ─────────────────────────────────────────────────────────────────────────────
cv::Mat OpenvinoOcrEngine::resizeForDet(const cv::Mat &src,
                                         float &scaleH,
                                         float &scaleW) const
{
    int h = src.rows, w = src.cols;
    float ratio = 1.0f;
    if (std::max(h, w) > m_maxSideLen)
        ratio = static_cast<float>(m_maxSideLen) / std::max(h, w);

    int newH = static_cast<int>(std::round(h * ratio / 32.0f) * 32);
    int newW = static_cast<int>(std::round(w * ratio / 32.0f) * 32);
    newH = std::max(newH, 32);
    newW = std::max(newW, 32);

    scaleH = static_cast<float>(h) / newH;
    scaleW = static_cast<float>(w) / newW;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    return resized;
}

// ─────────────────────────────────────────────────────────────────────────────
// threshMap — verbatim copy from PaddleOcrEngine
// ─────────────────────────────────────────────────────────────────────────────
cv::Mat OpenvinoOcrEngine::threshMap(const float *data, int h, int w) const
{
    cv::Mat prob(h, w, CV_32FC1);
    for (int y = 0; y < h; ++y) {
        float *row = prob.ptr<float>(y);
        for (int x = 0; x < w; ++x)
            row[x] = data[y * w + x];
    }
    return prob;
}

// ─────────────────────────────────────────────────────────────────────────────
// boxScoreFast — verbatim copy from PaddleOcrEngine
// ─────────────────────────────────────────────────────────────────────────────
float OpenvinoOcrEngine::boxScoreFast(const cv::Mat &pred,
                                       const std::vector<cv::Point> &box) const
{
    cv::Rect bbox = cv::boundingRect(box);
    bbox &= cv::Rect(0, 0, pred.cols, pred.rows);
    if (bbox.area() <= 0) return 0.0f;

    cv::Mat mask = cv::Mat::zeros(bbox.height, bbox.width, CV_8UC1);
    std::vector<cv::Point> shifted;
    shifted.reserve(box.size());
    for (const auto &p : box)
        shifted.push_back(cv::Point(p.x - bbox.x, p.y - bbox.y));
    std::vector<std::vector<cv::Point>> contours{shifted};
    cv::fillPoly(mask, contours, cv::Scalar(1));
    return static_cast<float>(cv::mean(pred(bbox), mask)[0]);
}

// ─────────────────────────────────────────────────────────────────────────────
// unclip — verbatim copy from PaddleOcrEngine (see there for why every side,
//          not every corner, is pushed out)
// ─────────────────────────────────────────────────────────────────────────────
std::vector<cv::Point>
OpenvinoOcrEngine::unclip(const std::vector<cv::Point> &box, float ratio) const
{
    const double area = std::abs(cv::contourArea(box));
    const double peri = cv::arcLength(box, true);
    if (peri < 1e-3) return box;
    const float distance = static_cast<float>(area * ratio / peri);

    cv::RotatedRect grown = cv::minAreaRect(box);
    grown.size.width  += 2.0f * distance;
    grown.size.height += 2.0f * distance;

    cv::Point2f corners[4];
    grown.points(corners);
    std::vector<cv::Point> out;
    out.reserve(4);
    for (const cv::Point2f &c : corners)
        out.emplace_back(cvRound(c.x), cvRound(c.y));
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// boxesFromBitmap — verbatim copy from PaddleOcrEngine
// ─────────────────────────────────────────────────────────────────────────────
std::vector<std::vector<cv::Point>>
OpenvinoOcrEngine::boxesFromBitmap(const cv::Mat &pred,
                                    const cv::Mat &bitmap,
                                    float scaleH, float scaleW,
                                    int origH, int origW) const
{
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(bitmap, contours, hierarchy,
                     cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    std::vector<std::vector<cv::Point>> boxes;
    for (const auto &cnt : contours) {
        if (cnt.size() < 4) continue;
        cv::RotatedRect rr = cv::minAreaRect(cnt);
        if (rr.size.width < 3 || rr.size.height < 3) continue;

        cv::Point2f rectPts[4];
        rr.points(rectPts);
        std::vector<cv::Point> box;
        box.reserve(4);
        for (int i = 0; i < 4; ++i)
            box.push_back(cv::Point(static_cast<int>(rectPts[i].x),
                                     static_cast<int>(rectPts[i].y)));

        if (boxScoreFast(pred, box) < m_boxThresh) continue;

        box = unclip(box, m_unclipRatio);
        if (box.empty()) continue;

        for (auto &p : box) {
            p.x = std::min(std::max(
                static_cast<int>(std::round(p.x * scaleW)), 0), origW - 1);
            p.y = std::min(std::max(
                static_cast<int>(std::round(p.y * scaleH)), 0), origH - 1);
        }
        // Canonical TL, TR, BR, BL -- see orderBoxCorners.
        orderBoxCorners(box);
        boxes.push_back(box);
    }
    return boxes;
}

// ─────────────────────────────────────────────────────────────────────────────
// decodeDetOutput — verbatim copy from PaddleOcrEngine
// ─────────────────────────────────────────────────────────────────────────────
std::vector<std::vector<cv::Point>>
OpenvinoOcrEngine::decodeDetOutput(const float *data, int h, int w,
                                    float scaleH, float scaleW,
                                    int origH, int origW) const
{
    cv::Mat prob = threshMap(data, h, w);
    cv::Mat bitmap;
    cv::threshold(prob, bitmap, m_detThresh, 255, cv::THRESH_BINARY);
    bitmap.convertTo(bitmap, CV_8UC1);
    return boxesFromBitmap(prob, bitmap, scaleH, scaleW, origH, origW);
}

// ─────────────────────────────────────────────────────────────────────────────
// runDet — INFERENCE CALL SWAPPED (Ort::Session::Run -> ov::InferRequest)
//
//  Preprocessing (resize, ImageNet normalize, blob layout) is byte-for-byte
//  identical to PaddleOcrEngine::runDet. Only the block between building
//  `blob` and reading `outH`/`outW`/`data` differs.
// ─────────────────────────────────────────────────────────────────────────────
std::vector<std::vector<cv::Point>>
OpenvinoOcrEngine::runDet(const cv::Mat &bgrImg, double &timeMs)
{
    auto t0 = high_resolution_clock::now();

    float scaleH = 1.0f, scaleW = 1.0f;
    cv::Mat resized = resizeForDet(bgrImg, scaleH, scaleW);

    // Normalise: ImageNet mean/std (BGR channel order)
    cv::Mat fimg;
    resized.convertTo(fimg, CV_32FC3, 1.0 / 255.0);
    std::vector<cv::Mat> ch(3);
    cv::split(fimg, ch);
    static constexpr float MB = 0.406f, MG = 0.456f, MR = 0.485f;
    static constexpr float SB = 0.225f, SG = 0.224f, SR = 0.229f;
    ch[0] = (ch[0] - MB) / SB;
    ch[1] = (ch[1] - MG) / SG;
    ch[2] = (ch[2] - MR) / SR;

    int H = resized.rows, W = resized.cols;
    std::vector<float> blob(3 * H * W);
    for (int c = 0; c < 3; ++c) {
        float *dst = blob.data() + c * H * W;
        for (int y = 0; y < H; ++y)
            std::memcpy(dst + y * W,
                        ch[c].ptr<float>(y),
                        W * sizeof(float));
    }

    // ── OpenVINO inference (dynamic H×W — det IR was converted with a
    //    bounded dynamic shape, so reshape/recompile is NOT needed here,
    //    just set_input_tensor with this call's actual shape) ────────────────
    ov::Tensor inputTensor(ov::element::f32,
                            {1, 3, static_cast<size_t>(H), static_cast<size_t>(W)},
                            blob.data());
    m_detInfer.set_input_tensor(inputTensor);
    m_detInfer.infer();

    ov::Tensor outputTensor = m_detInfer.get_output_tensor();

    timeMs = duration<double, std::milli>(
        high_resolution_clock::now() - t0).count();

    auto outShape = outputTensor.get_shape();
    int outH = static_cast<int>(outShape[2]);
    int outW = static_cast<int>(outShape[3]);
    const float *data = outputTensor.data<float>();

    return decodeDetOutput(data, outH, outW,
                            scaleH, scaleW,
                            bgrImg.rows, bgrImg.cols);
}

// ─────────────────────────────────────────────────────────────────────────────
// prepareRecInput — verbatim copy from PaddleOcrEngine
// ─────────────────────────────────────────────────────────────────────────────
cv::Mat OpenvinoOcrEngine::prepareRecInput(const cv::Mat &crop, float *usedFraction) const
{
    if (usedFraction) *usedFraction = 1.0f;
    int h = crop.rows, w = crop.cols;
    if (h == 0 || w == 0) return cv::Mat();

    float ratio = static_cast<float>(w) / h;
    const int naturalW = std::max(1, static_cast<int>(std::ceil(m_recImgH * ratio)));
    // Dynamic: PaddleOCR's width -- the crop's own, never narrower than the
    // model's stored width. Fixed: squeeze everything into the stored 320 (donor),
    // which compresses long phrases until their spaces disappear.
    const int canvasW = m_recDynamic ? std::max(m_recImgWMax, std::min(naturalW, m_recImgWCap))
                                     : m_recImgWMax;
    int newW = std::min(naturalW, canvasW);

    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(newW, m_recImgH),
               0, 0, cv::INTER_LINEAR);

    // Pad with MID-GREY, not black. PaddleOCR normalises first and then pads
    // with zeros, and zero after (x/255 - 0.5)/0.5 is mid-grey. The donor padded
    // black before normalising, so every word reached the recogniser with a
    // black bar after it -- which it read as trailing junk ("...lb", "...lwb").
    cv::Mat padded(m_recImgH, canvasW, CV_8UC3,
                   cv::Scalar(128, 128, 128));
    resized.copyTo(padded(cv::Rect(0, 0, resized.cols, resized.rows)));
    if (usedFraction && canvasW > 0)
        *usedFraction = static_cast<float>(newW) / static_cast<float>(canvasW);
    return padded;
}

// ─────────────────────────────────────────────────────────────────────────────
// runCls — INFERENCE CALL SWAPPED
// ─────────────────────────────────────────────────────────────────────────────
int OpenvinoOcrEngine::runCls(const cv::Mat &crop,
                               float &score, double &timeMs)
{
    score = 1.0f; timeMs = 0.0;
    if (!m_clsLoaded || crop.empty()) return 0;

    auto t0 = high_resolution_clock::now();

    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(m_clsImgW, m_clsImgH),
               0, 0, cv::INTER_LINEAR);
    cv::Mat fimg;
    resized.convertTo(fimg, CV_32FC3, 1.0 / 255.0);
    std::vector<cv::Mat> ch(3);
    cv::split(fimg, ch);

    std::vector<float> blob(3 * m_clsImgH * m_clsImgW);
    for (int c = 0; c < 3; ++c) {
        float *dst = blob.data() + c * m_clsImgH * m_clsImgW;
        for (int y = 0; y < m_clsImgH; ++y)
            std::memcpy(dst + y * m_clsImgW,
                        ch[c].ptr<float>(y),
                        m_clsImgW * sizeof(float));
    }

    ov::Tensor inputTensor(ov::element::f32,
                            {1, 3, static_cast<size_t>(m_clsImgH), static_cast<size_t>(m_clsImgW)},
                            blob.data());
    m_clsInfer.set_input_tensor(inputTensor);
    m_clsInfer.infer();

    ov::Tensor outputTensor = m_clsInfer.get_output_tensor();

    timeMs = duration<double, std::milli>(
        high_resolution_clock::now() - t0).count();

    const float *out = outputTensor.data<float>();
    int   label = (out[0] > out[1]) ? 0 : 1;
    float s0    = std::exp(out[0]), s1 = std::exp(out[1]);
    score       = (label == 0) ? s0 / (s0 + s1) : s1 / (s0 + s1);
    return label;
}

// ─────────────────────────────────────────────────────────────────────────────
// runRec — INFERENCE CALL SWAPPED
// ─────────────────────────────────────────────────────────────────────────────
std::string OpenvinoOcrEngine::runRec(const cv::Mat &crop,
                                       float &score, std::vector<float> &charScores,
                                       std::vector<cv::Vec2f> &charSpans,
                                       std::vector<std::string> &charRunnerUp,
                                       std::vector<float> &charRunnerUpScores,
                                       double &timeMs,
                                       std::vector<float> *outLogits,
                                       int *outT, int *outC,
                                       std::vector<int> *outSteps)
{
    score = 0.0f; timeMs = 0.0; charScores.clear(); charSpans.clear();
    charRunnerUp.clear(); charRunnerUpScores.clear();
    if (crop.empty()) return "";

    auto t0 = high_resolution_clock::now();

    float usedFraction = 1.0f;
    cv::Mat padded = prepareRecInput(crop, &usedFraction);
    if (padded.empty()) return "";

    // Recognition normalisation: (x/255 - 0.5) / 0.5
    cv::Mat fimg;
    padded.convertTo(fimg, CV_32FC3, 1.0 / 255.0);
    fimg = (fimg - 0.5f) / 0.5f;

    int H = fimg.rows, W = fimg.cols;
    std::vector<float> blob(3 * H * W);
    std::vector<cv::Mat> ch(3);
    cv::split(fimg, ch);
    for (int c = 0; c < 3; ++c) {
        float *dst = blob.data() + c * H * W;
        for (int y = 0; y < H; ++y)
            std::memcpy(dst + y * W,
                        ch[c].ptr<float>(y),
                        W * sizeof(float));
    }

    ov::Tensor inputTensor(ov::element::f32,
                            {1, 3, static_cast<size_t>(H), static_cast<size_t>(W)},
                            blob.data());
    m_recInfer.set_input_tensor(inputTensor);
    m_recInfer.infer();

    ov::Tensor outputTensor = m_recInfer.get_output_tensor();

    timeMs = duration<double, std::milli>(
        high_resolution_clock::now() - t0).count();

    auto outShape = outputTensor.get_shape();
    int  T        = static_cast<int>(outShape[1]);
    int  C        = static_cast<int>(outShape[2]);
    const float *logits = outputTensor.data<float>();

    // CTC greedy decode — identical to PaddleOcrEngine::runRec.
    // The PaddleOCR rec model outputs softmax probabilities directly —
    // do NOT apply softmax again.
    std::string text;
    float   totalScore = 0.0f;
    int     count      = 0;
    int     lastIdx    = 0;

    /*
     * Pass 1 -- collect the spikes.
     *
     * A CTC recogniser does not mark out where a character starts and ends.
     * It reads the crop as T timesteps and fires at the ONE timestep where it
     * decided it had seen a character, blank either side. Measured on a clean
     * six-character crop, every emission was exactly one timestep wide, so
     * there is no run of argmax to widen into -- the first attempt at this
     * scanned forward while the argmax held and produced boxes identical to
     * the single-timestep ones it replaced.
     */
    struct Spike { int t; float prob; int cls; int second; float secondProb; };
    std::vector<Spike> spikes;

    /*
     * With a declared character set, argmax and runner-up both run over that
     * set only -- the blank always stays in play, because it is what separates
     * one character from the next. Without one, every class competes, exactly
     * as before.
     */
    /*
     * The raw grid, when the caller asked for it. Copied before the decode so
     * it is exactly what the decode saw, and skipped entirely otherwise.
     */
    if (outLogits && outT && outC) {
        outLogits->assign(logits, logits + size_t(T) * size_t(C));
        *outT = T; *outC = C;
    }

    const bool restricted = !m_allowedIdx.empty();

    for (int t = 0; t < T; ++t) {
        const float *step = logits + t * C;

        int   bi = 0;
        float bp = step[0];                       // the blank
        if (restricted) {
            for (const int c : m_allowedIdx)
                if (c < C && step[c] > bp) { bp = step[c]; bi = c; }
        } else {
            bi = static_cast<int>(std::max_element(step, step + C) - step);
            bp = step[bi];   // already a probability — no softmax needed
        }

        if (bi != 0 && bi != lastIdx) {
            if (bi < static_cast<int>(m_charList.size())) {
                /*
                 * The RUNNER-UP at this timestep.
                 *
                 * A confidence on its own cannot separate a character the
                 * model is sure of from one it guessed between two
                 * candidates: 0.61 for "2" reads very differently when the
                 * second choice is "3" at 0.33 than when it is "W" at 0.002.
                 * The margin between them is what industrial verification
                 * judges on, and on this very model a clean "1" came back
                 * with "I" as runner-up and a "7" with "Z" -- the pairs that
                 * actually go wrong on stamped metal.
                 *
                 * One extra pass over C floats, only at the timesteps that
                 * emit, which is a handful per string.
                 */
                int   si = -1;
                float sp = 0.0f;
                if (restricted) {
                    for (const int c : m_allowedIdx)
                        if (c != bi && c < C && step[c] > sp) { sp = step[c]; si = c; }
                } else {
                    for (int c = 0; c < C; ++c) {
                        if (c == bi) continue;
                        if (step[c] > sp) { sp = step[c]; si = c; }
                    }
                }

                text       += m_charList[static_cast<size_t>(bi)];
                totalScore += bp;
                charScores.push_back(bp);
                charRunnerUp.push_back(
                    (si >= 0 && si < static_cast<int>(m_charList.size()))
                        ? m_charList[static_cast<size_t>(si)] : std::string());
                charRunnerUpScores.push_back(sp);
                spikes.push_back({t, bp, bi, si, sp});
                if (outSteps) outSteps->push_back(t);
                ++count;
            }
        }
        lastIdx = bi;
    }

    /*
     * Pass 2 -- turn the spikes into extents.
     *
     * Each character owns the territory halfway to the spike either side of
     * it, so the characters tile the crop instead of being six narrow markers
     * with gaps between them. The first and last extend by half the median
     * pitch, which is the best estimate available for where the string's own
     * ends lie.
     *
     * Deriving the boundaries from the spacing has a second use: the pitch is
     * now a measured quantity, so a gap between two spikes much wider than
     * the median is evidence of a character that was not read -- which is the
     * question a verification tool is really being asked.
     *
     * Normalised to the crop rather than the padded canvas, so the caller
     * needs to know neither the model's input width nor how much of it was
     * padding. Clamped, because a character landing in the padding would
     * otherwise fall outside 0..1.
     */
    {
        const size_t n = spikes.size();
        std::vector<float> centres(n);
        for (size_t i = 0; i < n; ++i)
            centres[i] = static_cast<float>(spikes[i].t) + 0.5f;

        float halfPitch = 0.5f;
        if (n >= 2) {
            std::vector<float> gaps;
            gaps.reserve(n - 1);
            for (size_t i = 1; i < n; ++i)
                gaps.push_back(centres[i] - centres[i - 1]);
            std::sort(gaps.begin(), gaps.end());
            halfPitch = gaps[gaps.size() / 2] * 0.5f;
        }

        for (size_t i = 0; i < n; ++i) {
            const float left  = (i > 0)     ? (centres[i - 1] + centres[i]) * 0.5f
                                            : centres[i] - halfPitch;
            const float right = (i + 1 < n) ? (centres[i] + centres[i + 1]) * 0.5f
                                            : centres[i] + halfPitch;

            if (T > 0 && usedFraction > 1e-6f) {
                const float u0 = left  / T / usedFraction;
                const float u1 = right / T / usedFraction;
                charSpans.push_back(cv::Vec2f(std::min(1.0f, std::max(0.0f, u0)),
                                              std::min(1.0f, std::max(0.0f, u1))));
            } else {
                charSpans.push_back(cv::Vec2f(0.0f, 1.0f));
            }
        }
    }
    score = (count > 0) ? totalScore / count : 0.0f;
    return text;
}

// ─────────────────────────────────────────────────────────────────────────────
// getRotatedCrop — verbatim copy from paddle_ocr_engine.cpp (file-local helper)
// ─────────────────────────────────────────────────────────────────────────────
static cv::Mat getRotatedCrop(const cv::Mat &src, const std::vector<cv::Point> &box)
{
    if (box.size() < 4 || src.empty()) return cv::Mat();

    std::vector<cv::Point2f> pts;
    pts.reserve(4);
    for (int i = 0; i < 4; ++i)
        pts.push_back(cv::Point2f(static_cast<float>(box[i].x),
                                   static_cast<float>(box[i].y)));

    cv::Point2f tl, tr, br, bl;
    float minSum = FLT_MAX, maxSum = -FLT_MAX;
    float minDiff = FLT_MAX, maxDiff = -FLT_MAX;
    int tlIdx = 0, brIdx = 0, trIdx = 0, blIdx = 0;
    for (int i = 0; i < 4; ++i) {
        float s = pts[i].x + pts[i].y;
        float d = pts[i].x - pts[i].y;
        if (s < minSum)  { minSum  = s; tlIdx = i; }
        if (s > maxSum)  { maxSum  = s; brIdx = i; }
        // d = x - y is LARGEST at top-right (big x, small y) and SMALLEST at
        // bottom-left. The donor had these two the other way round -- PaddleOCR
        // takes argmin/argmax of y - x, and the sign flip was missed when that
        // became x - y -- which warped every detected box into a transposed
        // strip that the portrait-rotation below then left mirrored. Only the
        // flip-retry ladder (min flip score) was hiding it.
        if (d > maxDiff) { maxDiff = d; trIdx = i; }
        if (d < minDiff) { minDiff = d; blIdx = i; }
    }
    tl = pts[tlIdx]; tr = pts[trIdx];
    br = pts[brIdx]; bl = pts[blIdx];

    float widthTop    = std::sqrt(std::pow(tr.x - tl.x, 2) + std::pow(tr.y - tl.y, 2));
    float widthBottom = std::sqrt(std::pow(br.x - bl.x, 2) + std::pow(br.y - bl.y, 2));
    int cropW = static_cast<int>(std::max(widthTop, widthBottom));

    float heightLeft  = std::sqrt(std::pow(bl.x - tl.x, 2) + std::pow(bl.y - tl.y, 2));
    float heightRight = std::sqrt(std::pow(br.x - tr.x, 2) + std::pow(br.y - tr.y, 2));
    int cropH = static_cast<int>(std::max(heightLeft, heightRight));

    cropW = std::max(cropW, 1);
    cropH = std::max(cropH, 1);

    cv::Point2f srcPts[4] = { tl, tr, br, bl };
    cv::Point2f dstPts[4] = {
        cv::Point2f(0.f,              0.f),
        cv::Point2f(float(cropW - 1), 0.f),
        cv::Point2f(float(cropW - 1), float(cropH - 1)),
        cv::Point2f(0.f,              float(cropH - 1))
    };
    cv::Mat M = cv::getPerspectiveTransform(srcPts, dstPts);
    cv::Mat dst;
    cv::warpPerspective(src, dst, M, cv::Size(cropW, cropH),
                        cv::INTER_CUBIC, cv::BORDER_REPLICATE);

    if (static_cast<float>(dst.rows) >= static_cast<float>(dst.cols) * 1.5f) {
        cv::Mat rotated;
        cv::transpose(dst, rotated);
        cv::flip(rotated, rotated, 0);
        return rotated;
    }
    return dst;
}

// ─────────────────────────────────────────────────────────────────────────────
// runOCR — top-level pipeline, identical control flow to PaddleOcrEngine.
//          NORMAL MODE crops each detected box with getRotatedCrop(), as the
//          loop below does (an older note here said it was unused).
// ─────────────────────────────────────────────────────────────────────────────
OcrRawResult OpenvinoOcrEngine::runOCR(const cv::Mat &image)
{
    OcrRawResult result;
    if (!m_initialized || image.empty()) {
        std::cerr << "[OpenvinoOcrEngine] Not initialized or empty image." << std::endl;
        return result;
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    auto totalT0 = high_resolution_clock::now();

    cv::Mat bgr;
    if      (image.channels() == 1) cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4) cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    else                            bgr = image.clone();

    cv::Mat proc = preprocessImage(bgr, /*upscale=*/!m_bypassDetection);

    if (proc.cols > 1500 || proc.rows > 1500) {
        float sc = 1500.0f / std::max(proc.cols, proc.rows);
        cv::resize(proc, proc, cv::Size(), sc, sc, cv::INTER_AREA);
    }

    // proc can be a different size than bgr (the image this call actually
    // received): preprocessImage() may 2x-upscale small crops, and the cap
    // just above downscales anything over 1500px on its long side -- which
    // triggers on essentially any "whole PCB"-sized multi-instance crop,
    // since those easily exceed 1500px. Detection runs entirely in proc's
    // coordinate space, so every box below needs scaling back into bgr's
    // space before being returned -- callers (OcrTool::mapCropPointToFrame)
    // map box coordinates assuming they're in the same space as the image
    // passed into this call, not whatever internal resolution det/rec ran
    // at.
    const float boxScaleX = static_cast<float>(bgr.cols) / static_cast<float>(proc.cols);
    const float boxScaleY = static_cast<float>(bgr.rows) / static_cast<float>(proc.rows);

    double detMs = 0.0;
    std::vector<std::vector<cv::Point>> boxes;

    if (!m_bypassDetection) {
        boxes = runDet(proc, detMs);
        sortBoxesReadingOrder(boxes);   // PaddleOCR sorted_boxes(): see OcrEngineBase.h
        qDebug() << "[OpenvinoOcrEngine] Detected" << boxes.size()
                 << "box(es) in" << detMs << "ms";
    }

    result.detTimeMs = detMs;

    if (!m_bypassDetection && boxes.empty()) {
        result.totalTimeMs = duration<double, std::milli>(
            high_resolution_clock::now() - totalT0).count();
        return result;
    }

    double clsMsTotal = 0.0, recMsTotal = 0.0;

    if (m_bypassDetection) {
        cv::Mat recInput = proc;
        {
            const cv::Rect band = textBandRows(proc);   // see OcrEngineBase.h
            if (band.height < proc.rows) {
                recInput = proc(band).clone();
                qDebug() << "[OpenvinoOcrEngine] Bypass: tight-cropped rows"
                         << band.y << "to" << (band.y + band.height - 1)
                         << "(" << recInput.rows << "x" << recInput.cols << ")";
            }
        }

        if (m_useCls && m_clsLoaded) {
            float clsScore = 0.0f;
            double clsMs = 0.0;
            if (runCls(recInput, clsScore, clsMs) == 1 &&
                clsScore > m_clsThresh) {
                cv::rotate(recInput, recInput, cv::ROTATE_180);
            }
            clsMsTotal += clsMs;
        }

        float recScore = 0.0f;
        double recMs   = 0.0;
        std::vector<float> charScores;
        std::vector<cv::Vec2f> charSpans;
        std::vector<std::string> charRunnerUp;
        std::vector<float> charRunnerUpScores;
        /* Only allocated when the caller asked to keep the grid. */
        std::vector<float> gridBuf; int gridT = 0, gridC = 0;
        std::vector<int>   stepBuf;
        std::string txt = runRec(recInput, recScore, charScores, charSpans,
                                 charRunnerUp, charRunnerUpScores, recMs,
                                 m_retainLogits ? &gridBuf : nullptr,
                                 m_retainLogits ? &gridT   : nullptr,
                                 m_retainLogits ? &gridC   : nullptr,
                                 m_retainLogits ? &stepBuf : nullptr);

        if (!txt.empty() && recScore >= 0.0f) {
            // The whole ORIGINAL image (bgr), not proc -- avoids the same
            // proc-vs-bgr scale mismatch described above.
            std::vector<cv::Point> fullBox = {
                {0, 0}, {bgr.cols, 0},
                {bgr.cols, bgr.rows}, {0, bgr.rows}
            };
            result.boxes.push_back(fullBox);
            result.texts.push_back(txt);
            result.scores.push_back(recScore);
            result.charScores.push_back(charScores);
            result.charSpans.push_back(charSpans);
            if (m_retainLogits) {
                result.logits.push_back(std::move(gridBuf));
                result.logitsT.push_back(gridT);
                result.logitsC.push_back(gridC);
                result.charTimesteps.push_back(std::move(stepBuf));
            }
            result.charRunnerUp.push_back(charRunnerUp);
            result.charRunnerUpScores.push_back(charRunnerUpScores);
        }
        recMsTotal += recMs;
        result.recTimeMs   = recMsTotal;
        result.totalTimeMs = duration<double, std::milli>(
            high_resolution_clock::now() - totalT0).count();
        return result;
    }

    // ── NORMAL MODE: det boxes → getRotatedCrop → cls → rec ──────────────────
    // getRotatedCrop() perspective-warps to the box's own (possibly rotated)
    // corners instead of flattening it to an axis-aligned bounding rect --
    // that flattening was the actual bug: on anything but near-horizontal
    // text (e.g. PCB silkscreen printed sideways/at an angle) a bounding
    // rect of a rotated quad pulls in whatever neighboring background sits
    // inside its axis-aligned extent and hands rec a crop with the wrong
    // aspect ratio, which is why recognition on detected boxes was so much
    // worse than on a manually-drawn, precisely-rotated ROI (bypass mode)
    // even though the box itself was positioned correctly.
    for (size_t i = 0; i < boxes.size(); ++i) {
        cv::Mat crop;
        if (m_recFromOriginal) {
            // Boxes are in proc's space; the untouched input can differ in size
            // (proc is upscaled for small crops and capped at 1500 px).
            std::vector<cv::Point> inOriginal;
            inOriginal.reserve(boxes[i].size());
            for (const cv::Point &pt : boxes[i])
                inOriginal.emplace_back(static_cast<int>(std::round(pt.x * boxScaleX)),
                                        static_cast<int>(std::round(pt.y * boxScaleY)));
            crop = getRotatedCrop(bgr, inOriginal);
        } else {
            crop = getRotatedCrop(proc, boxes[i]);
        }
        if (crop.empty()) continue;

        double clsMs = 0.0;
        if (m_useCls && m_clsLoaded) {
            float clsScore = 0.0f;
            if (runCls(crop, clsScore, clsMs) == 1 &&
                clsScore > m_clsThresh)
                cv::rotate(crop, crop, cv::ROTATE_180);
            clsMsTotal += clsMs;
        }

        float recScore = 0.0f;
        double recMs   = 0.0;
        std::vector<float> charScores;
        std::vector<cv::Vec2f> charSpans;
        std::vector<std::string> charRunnerUp;
        std::vector<float> charRunnerUpScores;
        /* Only allocated when the caller asked to keep the grid. */
        std::vector<float> gridBuf; int gridT = 0, gridC = 0;
        std::vector<int>   stepBuf;
        std::string txt = runRec(crop, recScore, charScores, charSpans,
                                 charRunnerUp, charRunnerUpScores, recMs,
                                 m_retainLogits ? &gridBuf : nullptr,
                                 m_retainLogits ? &gridT   : nullptr,
                                 m_retainLogits ? &gridC   : nullptr,
                                 m_retainLogits ? &stepBuf : nullptr);

        if (!txt.empty() && recScore >= 0.0f) {
            std::vector<cv::Point> scaledBox;
            scaledBox.reserve(boxes[i].size());
            for (const cv::Point &pt : boxes[i])
                scaledBox.emplace_back(
                    static_cast<int>(std::round(pt.x * boxScaleX)),
                    static_cast<int>(std::round(pt.y * boxScaleY)));
            result.boxes.push_back(scaledBox);
            result.texts.push_back(txt);
            result.scores.push_back(recScore);
            result.charScores.push_back(charScores);
            result.charSpans.push_back(charSpans);
            if (m_retainLogits) {
                result.logits.push_back(std::move(gridBuf));
                result.logitsT.push_back(gridT);
                result.logitsC.push_back(gridC);
                result.charTimesteps.push_back(std::move(stepBuf));
            }
            result.charRunnerUp.push_back(charRunnerUp);
            result.charRunnerUpScores.push_back(charRunnerUpScores);
        }
        clsMsTotal += clsMs;
        recMsTotal += recMs;
    }

    result.clsTimeMs   = clsMsTotal;
    result.recTimeMs   = recMsTotal;
    result.totalTimeMs = duration<double, std::milli>(
        high_resolution_clock::now() - totalT0).count();

    qDebug() << "[OpenvinoOcrEngine] det=" << result.detTimeMs
             << "cls=" << clsMsTotal
             << "rec=" << recMsTotal
             << "total=" << result.totalTimeMs << "ms";
    return result;
}

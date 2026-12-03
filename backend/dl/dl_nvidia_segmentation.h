#ifndef DL_NVIDIA_SEGMENT_H
#define DL_NVIDIA_SEGMENT_H

#include "programs_structures.h"
#include "EngineCatalog.h"
#include "sv_deep_learning_section.h"
#include "ModelClasses.h"

#include <onnxruntime_cxx_api.h>
#include <opencv2/dnn/dnn.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

/*
 * Segmentation: a deep-learning model marks defect pixels inside the ROI, and
 * the feature counts the defect regions it finds.
 *
 * ---- What the operator does ----------------------------------------------
 *
 * Draw the ROI over the area the model was trained on, upload the model with
 * the feature selected -- the .zip Qualviz downloads, or a bare .onnx -- and
 * say which of its classes are OK, NOK or ignored. Then set Min/Max. Each
 * feature carries its OWN model and class outputs, so any number of
 * segmentation features can run side by side with different models.
 *
 * ---- Classes --------------------------------------------------------------
 *
 * Every class the model has (vision/dl/ModelClasses.h) is assigned an output:
 *
 *   NOK     its regions are drawn red and COUNTED -- the feature's value
 *   OK      drawn green and labelled, never counted
 *   IGNORE  not looked at
 *
 * The donor flagged class 1 alone and let every other class through, so a
 * three-plane model's second defect class ("plus") could never fail a part.
 * Without a table every class is NOK, as Qualviz's own dialog defaults.
 *
 * ---- Model contract -------------------------------------------------------
 *
 * ONNX, run on ONNX Runtime -- on the GPU where this build of it has CUDA
 * (Jetson) and the feature's "Use GPU" is on, else on the CPU. The donor's
 * cv::dnn and HTTP inference paths are gone: cv::dnn cannot run these models
 * on the Pi build ("fails on ONNX ops not supported by this build", the
 * donor's own note), and the HTTP path talked to a Python server this project
 * does not have.
 *
 *   input   [1, C, H, W] float, C = 1 (grey) or 3 (RGB), pixels scaled 0..1
 *   output  [1, K, h, w] float, one plane per class
 *             K == 1   probability of GOOD; class 1 where 1 - p is high
 *                      (the donor's pred_on_segmentation_w_lar_comp)
 *             K >= 2   per-pixel argmax; plane 0 is the background and
 *                      every other plane a class
 *                      (pred_segmentation_19oct_2_class_w_crop / _ort)
 *
 * C, H, W and K are read from the graph, not from the file name. A file whose
 * first byte is not the ONNX magic 0x08 is taken to be the donor's encrypted
 * format and decrypted on load.
 *
 * Part masking: when the model ships with a preprocessing file -- either
 * "<model name>.preprocessing.json" beside it (model.onnx ->
 * model.preprocessing.json) or the donor's shared "preprocessing.json" in the
 * same folder -- the ROI is thresholded, the part
 * contour is masked and cropped square before inference, exactly as the
 * donor's apply_preprocessing does. Threshold and the two offsets come from
 * the feature; the rest (threshold type, contour index, hollow, hull,
 * background) from the file, as in the donor.
 *
 * ROIs: when the model's folder holds roi.json (Qualviz's "Fixed Multiple
 * ROI"), each rectangle in it -- fractions [x, y, w, h] of the feature's ROI
 * -- is inferred on its own, and the regions of all of them are judged
 * together. Draw the feature ROI over what the model was trained on (the
 * whole frame for [0, 0, 1, 1]) and the rectangles land where they did in
 * training.
 *
 * ---- Following the part ---------------------------------------------------
 *
 * This feature does not locate the part. With the Fixture panel on, the ROI is
 * carried through the fixture's transform and its pixels rectified back to
 * upright at the taught size (Tier 3, extractRectifiedPatchEx), so the model
 * sees the part as it was trained. Defects found in the patch are mapped back
 * onto the frame for the overlay. A fixture that fails to locate the part
 * skips the frame instead of inspecting the wrong place.
 *
 * ---- Output --------------------------------------------------------------
 *
 *   mParam[0], mParam[1]   number of NOK regions, judged against Min/Max
 *
 * The donor returned a bool: 1 when it found defect regions, which its
 * OUTPUT_TRUE_FALSE judge then PASSED (its own log line on that branch says
 * "returing 0"). The count replaces it, so the direction is set where it can
 * be seen: Min 0 / Max 0 fails any defect, Min 1 requires the segmented thing
 * to be present. A model that cannot run is always a failure, never a count
 * of zero.
 */

namespace ns_dl_nvidia_segmentation {

/*
 * One loaded model. Held by shared_ptr so a reload (a new model uploaded to
 * the feature) can replace it while a frame still running on the old one
 * finishes safely.
 */
struct OpenvinoSession;    // defined in the .cpp; see `ov` below

struct DNNModel {
    std::unique_ptr<Ort::Session> ort_session;
    /*
     * The OpenVINO alternative, when the feature asks for that engine.
     *
     * Exactly one of `ort_session` and `ov` is ever set. Held through an
     * incomplete type so that <openvino/openvino.hpp> stays out of this
     * header: only the files that actually talk to OpenVINO get its include
     * path (see CMakeLists), because putting the define on the whole target
     * rebuilds every source on the Pi for code that never looks at it. A
     * shared_ptr captures its deleter where the type IS complete, so a
     * forward declaration is all that is needed here.
     *
     * Why it exists: measured on this board, OpenVINO runs the same graph
     * about 1.8x faster than ONNX Runtime and, on an unquantized model,
     * returns bit-identical pixels - so it is speed with no accuracy cost
     * and nothing to re-verify.
     */
    std::shared_ptr<OpenvinoSession> ov;
    /*
     * OpenCV's dnn module, the third engine.
     *
     * Exactly one of `ort_session`, `ov` and `net` is ever set. It is here
     * because classification and anomaly detection have always been able to
     * run a model on OpenCV dnn and segmentation could not, so the same
     * recipe meant different things in different features. It is rarely the
     * fastest of the three and it usually refuses a quantised QDQ graph
     * outright, which is reported rather than hidden; what it is good for is
     * a graph the other two mis-handle.
     */
    cv::dnn::Net net;
    std::string input_name;
    std::string output_name;
    std::mutex mtx;            // serialises Run, as the donor did
    bool on_gpu = false;       // session runs on CUDA or TensorRT
    std::string device = "CPU"; // for the log: "CPU", "GPU (CUDA)", ...
    const char* engine = "ORT"; // for the log: "ORT" or "OpenVINO"

    int img_h = 0;             // the donor's square img_size, kept per axis
    int img_w = 0;
    int channels = 0;
    int num_classes = 0;

    // From the preprocessing file; see the header comment.
    bool do_preprocessing = false;
    std::string thresh_type;
    int contIdx = 0;
    bool isHollow = false;
    bool fithull = false;
    bool withBackground = false;
    std::string preprocessing_file;

    // The model's own class table: class_category_info.json beside it, else
    // generic names. Used until the feature has outputs assigned for it.
    std::vector<model_classes::ClassInfo> default_classes;

    /*
     * Qualviz's "Fixed Multiple ROI" (preprocessing.json "type"): roi.json
     * beside the model lists the rectangles the model was trained on, as
     * fractions [x, y, w, h] of the image. Here they are fractions of the
     * feature's ROI, and the model runs on each. Empty = the whole ROI once.
     */
    std::string preprocessing_type;
    std::vector<cv::Rect2f> rois;
};

/*
 * The regions one class produced, in PATCH coordinates. Split from the
 * donor's do_postprocessing_segmentation, which drew straight onto the
 * overlay at an rt offset -- with a fixture the patch is rotated relative to
 * the frame, so the caller maps the points instead of offsetting them.
 */
struct SegmentationResult {
    std::vector<std::vector<cv::Point>> defect_contours;
    std::vector<bool> is_region;            // per contour: outer, not a hole
    std::vector<cv::Point> centroid;        // per contour
    std::vector<int> confidence;            // per contour, 0..100; -1 = kept unchecked
    int region_count = 0;                   // outer contours only; holes are not regions
    double max_area_less_than_min_area = -1;
    double min_area_greater_than_min_area = -1;
};

// One class's mask and confidence over the ROI, as the donor built them.
struct ClassMask {
    int id = 0;
    cv::Mat mask;   // CV_8U, 255 where the class wins
    cv::Mat conf;   // CV_8U, its probability x 100 there, 0 elsewhere
};

/*
 * Where a model runs. TensorRtFp16 loads on CUDA first and moves to TensorRT
 * when its engine is ready -- built in the background, or read from the
 * engine cache. A device the ONNX Runtime build lacks degrades to the next.
 */
enum class Device { Cpu, Cuda, TensorRtFp16 };

/*
 * WHICH ENGINE runs the graph, chosen per feature in sParam[2].
 *
 * Orthogonal to the precision in sParam[3]: the engine decides who executes,
 * the precision decides which file. Any combination is valid, and OpenVINO
 * runs the quantized copies too.
 *
 * Measured on this board (Pi 4, Cortex-A72), same process, back to back,
 * with a second ONNX Runtime pass either side to prove the board held still:
 *
 *   FP32   ORT 3607 ms -> OpenVINO 2066 ms   1.75x, outputs BIT-IDENTICAL
 *   INT8   ORT 2458 ms -> OpenVINO 1770 ms   1.39x, outputs differ 0.001042
 *
 * On FP32 there is nothing to re-verify: the pixels are the same. On a
 * quantized copy the two engines round differently - a tenth of the 0.0102
 * that quantization itself already moves - so thresholds want a look.
 *
 * Empty means ORT, so every program written before this existed keeps running
 * exactly the engine it ran before.
 */
enum class Engine { Ort, OpenVino, Dnn };

/*
 * The recipe's words, shared with classification and anomaly detection - see
 * dl_backend::requested() in src/vision/dl/BackendRace.h, which reads the same
 * three strings from the same slot. Anything unrecognised, empty included, is
 * ONNX Runtime, so a program written before this choice existed keeps exactly
 * the engine it has always run.
 */
inline Engine engineFromName(const std::string& name)
{
    if (name == "openvino") return Engine::OpenVino;
    if (name == "dnn")      return Engine::Dnn;
    return Engine::Ort;
}

// What an operator reads on the overlay and in the log.
inline const char* engineName(Engine engine)
{
    switch (engine) {
    case Engine::OpenVino: return "OpenVINO";
    case Engine::Dnn:      return "OpenCV dnn";
    case Engine::Ort:      break;
    }
    return "ORT";
}

/*
 * The recipe's own word - the exact inverse of engineFromName. Separate from
 * engineName because that one is a display name: keying a cache or writing a
 * recipe off it would break the day someone rewords the overlay.
 */
inline const char* engineSlug(Engine engine)
{
    switch (engine) {
    case Engine::OpenVino: return "openvino";
    case Engine::Dnn:      return "dnn";
    case Engine::Ort:      break;
    }
    return "ort";
}

/*
 * Is OpenVINO in this binary at all?
 *
 * It is an optional dependency (VIZBOT_WITH_OPENVINO), present on boards that
 * have it installed and absent elsewhere, exactly as the OCR backend is
 * gated. A feature that asks for an engine this build does not have says so
 * and runs ONNX Runtime, because a missing engine must slow an inspection
 * down, never stop one.
 */
constexpr bool openvinoBuiltIn()
{
#ifdef VIZBOT_WITH_OPENVINO
    return true;
#else
    return false;
#endif
}


/*
 * `onnx_path` is where the WEIGHTS come from; `describes` is the model whose
 * sidecar files (classes, part masking, ROIs) apply. They are the same file
 * for an uploaded model and differ for a quantized copy -- see the definition.
 */
std::shared_ptr<DNNModel> load_ort_model_in_memory(
    const std::string& onnx_path,
    std::string& error_out,
    Device device = Device::Cpu,
    Engine engine = Engine::Ort,
    const std::string& describes = std::string());
/*
 * The catalog entry with the "Use GPU" and "TensorRT FP16" switches and their
 * help added where ONNX Runtime has those providers -- on a board without a
 * GPU the entry is returned as written.
 */
std::string with_gpu_switch(std::string xml);

/*
 * One inference, split into a mask per requested class id. `masks` comes in
 * with the ids set and goes out with mask/conf filled, at the ROI's size.
 * `run_ms`, when given, gets the time the model itself took.
 */
int pred_segmentation_ort(cv::Mat img, DNNModel& net,
                          std::vector<ClassMask>& masks,
                          const cv::Rect& boundingBox, const cv::Size& roiSize,
                          bool do_preprocessing, std::string& error_out,
                          double* run_ms = nullptr);

cv::Mat apply_preprocessing(cv::Mat img_roi, cv::Mat& mask, int thresh,
                            std::string thresh_type, int offsetHigh,
                            int offsetLow, int contIdx, bool isHollow,
                            bool fitHull, bool withBackground,
                            cv::Rect& bbox_out);

void do_postprocessing_segmentation(cv::Mat& mask_dl_out, cv::Mat& conf_msk,
                                    int min_area, int conf_threshold,
                                    SegmentationResult& out);

double dl_segmentation_caller(cv::Mat _img, cv::Rect rt,
                              common_variables1_args& camera_info1,
                              cv::Mat& OverlayImage, features* ftri,
                              bool& decision, bool is_calib, int frame_idx);

extern string xmlSnippet;

/*
 * Offer the quantization controls, on the boards where they are the right
 * answer.
 *
 * The Pi runs these models on four CPU cores, so a smaller model is the only
 * way to make one faster. The Jetson already has TensorRT FP16 -- built from
 * the FP32 model, on the GPU, measured at two and a half times CUDA -- and an
 * ONNX Runtime CPU INT8 copy there would be slower than either while taking
 * minutes to produce. So the switch appears on the Pi build and not on the
 * Jetson, rather than appearing everywhere and disappointing on one of them.
 */
std::string with_quantize_switch(std::string xml);

} // namespace ns_dl_nvidia_segmentation

class dl_nvidia_segmentation {
public:
    dl_nvidia_segmentation()
    {
        sv_func_map.insert(make_pair(
            "segmentation", &ns_dl_nvidia_segmentation::dl_segmentation_caller));

        /*
         * One catalog entry where the donor had four (dl_model_1..dl_model_4,
         * with dl_model_1 listed twice). The four existed because each held one
         * global model; the model now belongs to the feature, so one entry
         * covers any number of them.
         *
         * Parameters, against the donor's cParam1..6:
         *   - Confidence and Min defect area are unchanged.
         *   - Display is gone: its display_img() was a no-op, a switch wired to
         *     nothing.
         *   - Threshold / Offset low / Offset high moved to their own panel,
         *     since they only act when the model ships a preprocessing file.
         *     Their ranges are the donor's: the outline can only be pushed out
         *     and the hole only pulled in, i.e. masking can only keep MORE of
         *     the part, never cut into it.
         *   - widgetT5 > 0 is what shows the model upload; its value is unused.
         *   - bParam1 "Use GPU" exists only where ONNX Runtime has CUDA (the
         *     Jetson), so the Pi's catalog entry is unchanged. Default on.
         *     bParam2 "TensorRT FP16", only where it has TensorRT and shown
         *     while Use GPU is on. Default off: FP16 moves results slightly.
         *   - tParam1 (tPick="classes") holds the class outputs as JSON. The
         *     upload command fills it from the model, the editor draws it as
         *     the class table, and widgetT12 counting it is what makes the
         *     program XML save and reload it.
         *
         * Min 0 / Max 0: any NOK region fails the part. See the header.
         */
        ns_dl_nvidia_segmentation::xmlSnippet =
            dl_engine_catalog::with_engine_switch(
                ns_dl_nvidia_segmentation::with_quantize_switch(
                    ns_dl_nvidia_segmentation::with_gpu_switch(R"XML(
<feature
  name="segmentation"
  Type="segmentation"
  index="1"
  Active="1"

  widgetT1="0"
  widgetT2="5"
  widgetT3="0"
  widgetT4="0"
  widgetT5="1"
  widgetT6="0"
  widgetT7="0"
  widgetT8="0"
  widgetT9="0"
  widgetT10="0"
  widgetT11="0"
  widgetT12="1"
  widgetT13="0"

  Panel1="Model"
  PanelEnable1=""
  PanelSlot1="model"
  PanelHelp1="The trained segmentation model this feature runs. Each feature has its own, so several segmentation features can check different things with different models.&#10;&#10;Upload the .zip exactly as Qualviz's Download Model gives it, or the folder it unpacks to (pick it under model folder), or a bare .onnx file. Upload the zip or the folder, not the .onnx alone: the files beside the model are what carry its class names and outputs (class_category_info.json), its preprocessing (preprocessing.json) and the rectangles it was trained on (roi.json). Each roi.json rectangle is a fraction of this feature's ROI and is inferred on its own, so draw the ROI over what the model was trained on - the whole frame for [0, 0, 1, 1]. The rectangles are outlined in cyan when they are not the whole ROI. The model is loaded the next time the feature runs - the first frame after an upload takes longer while it loads - and replaced the same way.&#10;&#10;CLASS OUTPUTS: after an upload you are asked what each of the model's classes means for the part. NOK classes are drawn red and counted - that count is what Min and Max judge. OK classes are drawn green and labelled but never fail the part. IGNORE classes are not looked at. The choices are saved with the feature and apply to calibration and to run mode alike; change them any time with Assign outputs. A Qualviz zip brings the outputs chosen at download as the starting point and the class names with them; a bare .onnx lists its classes as Class 1, Class 2... all NOK.&#10;&#10;Until a model loads, every part FAILS and the overlay says why.&#10;&#10;QUANTIZED COPY: a smaller, faster version of the model you uploaded, generated on this board. Turn on &quot;Generate a quantized copy&quot;, choose a precision and press Quantize. The bar then shows which copy is building and how far it has got, and says so when it is built.&#10;&#10;ORT FP16 - half precision. No calibration images needed, takes seconds. On a Pi it is often NO faster than FP32, and sometimes slower, because the CPU has no half-precision kernels and ONNX Runtime casts around them; the measured speedup is shown so you can see which it is on your model.&#10;&#10;ORT INT8 STATIC - eight-bit weights and activations. Choosing it brings out the calibration picker, because it needs images first: 20 to 60 frames of real parts through this feature's ROI, good and bad, taken with the lighting the line runs. The ranges it measures from them are what the eight bits are spread over, so images that do not look like production give a model that does not judge like production. Choose the frames and press Quantize - one press sends them and starts the build. Generating takes a few minutes and uses the whole board; inspection keeps running but is slower meanwhile.&#10;&#10;Either way the copy is used for inspection as soon as it is ready, and the original stays on disk - switch the copy off to go back to it. QUANTIZATION IS LOSSY: areas and confidences move, so recheck Confidence and Min defect area on known good and bad parts afterwards. The largest output difference measured against FP32 is reported with the result.&#10;&#10;Upload a new model and its old quantized copy is ignored, not reused - generate it again for the new model."

  Panel2="Detection"
  PanelEnable2=""
  PanelHelp2="What counts as a region, for every class that is not ignored.&#10;&#10;CONFIDENCE: a region is kept only if the model's average confidence over it reaches this, in percent. Each kept region is labelled with its class and C and its confidence on the overlay - read those on real defects and on good parts to set it. Raise it to drop doubtful marks, lower it if real defects are missed.&#10;&#10;MIN DEFECT AREA: regions smaller than this, in pixels of the ROI, are ignored. A long thin region (8 times longer than wide - a crack or scratch) is kept whatever its size. The overlay line &quot;DL areas : a : b&quot; gives the largest region that was too small (a) and the smallest that was kept (b); set the area between them.&#10;&#10;JUDGE: the feature's value is the NUMBER of NOK regions, checked against the feature's own Min and Max. 0 and 0 fail a part with any NOK region. If the model marks something that must be PRESENT, make that class NOK and set Min to 1 or more."

  Panel3="Part masking"
  PanelEnable3="free"
  PanelHelp3="Only used when the model was trained on a masked part and its preprocessing file sits beside it (model.onnx with model.preprocessing.json, or a shared preprocessing.json in the same folder). Without that file these three do nothing.&#10;&#10;THRESHOLD separates the part from the background; the part's outline is then traced, everything outside it blanked, and the part cropped square before the model sees it.&#10;&#10;OFFSET HIGH pushes the traced outline outwards, in pixels, so the part's edge is not cut off. OFFSET LOW pulls the inner hole of a hollow part inwards (negative values) for the same reason. Both can only keep more of the part, never less.&#10;&#10;Set them to match what the model was trained with."

  Panel4="Fixture"
  PanelEnable4="fixture"
  PanelSlot4="fixture"
  PanelHelp4="Follow the part when it moves.&#10;&#10;OFF: the ROI stays exactly where it was drawn. That is right when the part is held in the same place every time.&#10;&#10;ON: a fixture feature locates the part once per frame, and the ROI's pixels are taken from where the part is now and turned back upright, so the model sees the part the way it was trained. Defects are drawn where they are on the part.&#10;&#10;If a fixture is enabled but fails to locate the part, the frame is skipped instead of inspecting the wrong place."

  Label1="Confidence (%)"
  cParam1="60"  cParamLL1="0"     cParamHL1="100"
  Group1="Detection"

  Label2="Min defect area (px)"
  cParam2="20"  cParamLL2="0"     cParamHL2="100000"
  Group2="Detection"

  Label3="Threshold"
  cParam3="30"  cParamLL3="0"     cParamHL3="255"
  Group3="Part masking"

  Label4="Offset low"
  cParam4="0"   cParamLL4="-1500" cParamHL4="1"
  Group4="Part masking"

  Label5="Offset high"
  cParam5="0"   cParamLL5="0"     cParamHL5="1500"
  Group5="Part masking"

  tLabel1="Class outputs"
  tParam1=""
  tGroup1="Model"
  tPick1="classes"

  sParam1="" sParam2="" sParam3="" sParam4="" sParam5=""

  Min="0"
  Max="0"
  unit="count"

  iParam1="0" iParam2="0" iParam3="0"
  iParam4="0" iParam5="0" iParam6="0"

  mParam1="0" mParam2="0" mParam3="0"
  mParam4="0" mParam5="0" mParam6="0"

  MomentBasedModification="0"
  ExactShapeROI="0"

  UseFixture="0"
  FixtureRef=""

  ROI_x="0"
  ROI_y="0"
  ROI_W="1000"
  ROI_H="1000"
  DeltaX="0"
  DeltaY="0"
/>
)XML")), "segmentation");
        sv_deep_learning_section::add(ns_dl_nvidia_segmentation::xmlSnippet);
    }
};

#endif // DL_NVIDIA_SEGMENT_H

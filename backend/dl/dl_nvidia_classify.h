#ifndef DL_NVIDIA_CLASSIFY_H
#define DL_NVIDIA_CLASSIFY_H



#include <mutex>
#include "programs_structures.h"
#include "EngineCatalog.h"
#include "sv_deep_learning_section.h"

#include <opencv2/dnn/dnn.hpp>
#include <chrono>
#include <string>
#include <vector>
#include <QString>
#include <QDebug>
#include <sys/stat.h>
#include <sys/types.h>

#include <onnxruntime_cxx_api.h>

#include "BackendRace.h"
#include "OpenvinoEngine.h"


struct dl_nvidia_classification_archive_struct{

    // ----Step 5 : declare the instances of strucutres you declared above, make sure to prepend namespace before using ::

};


namespace ns_dl_nvidia_classification{

// extern to access vars in nea by dl_cpp files


// ----Step 1 : declare your structures here
struct DNNModel {
    cv::dnn::Net net;
    int img_size;
    int channels;
    std::mutex mtx;  // mutex for thread-safe access
    int num_classes;
    void cleanup() {
        std::lock_guard<std::mutex> lock(mtx);
    }
    int thresh;
    string thresh_type;
    bool fithull;
    bool isHollow;
    bool withBackground;
    int contIdx;
    int offsetLow;
    int offsetHigh;
    bool do_preprocessing;
    string step_type;

    /*
     * The two engines, and which of them won the race at load time.
     *
     * Both members exist, only one is populated: `backend` says which, and
     * the loser is released so a model costs one engine's memory, not two.
     * See src/vision/dl/BackendRace.h for how the winner is chosen.
     */
    std::unique_ptr<Ort::Session> ort_session;   // ORT; `net` above is dnn's
    /*
     * OpenVINO's compiled model, held through an opaque pointer so this header
     * does not pull in ov/*.hpp -- see src/vision/dl/OpenvinoEngine.h. Null
     * unless `backend` is OpenVino.
     */
    std::shared_ptr<dl_openvino::Session> ov;
    dl_backend::Backend backend = dl_backend::Backend::None;

    // What the race measured, for the journal and the operator: -1 when that
    // engine never ran. `engine_note` is the one-line reason.
    double dnn_ms = -1.0;
    double ort_ms = -1.0;
    double ov_ms = -1.0;
    std::string engine_note;

    std::string input_name  = "x";
    std::string output_name = "softmax_1.tmp_0";

    /*
     * Whether this model can actually be inspected with.
     *
     * The single question every caller asks. It used to be spelled out at
     * each site as `use_ort ? ort_session == nullptr : net.empty()`, which
     * answered "no engine chosen yet" with whatever net.empty() happened to
     * say -- and net.empty() on a default-constructed Net is true, so that
     * read the right way by luck rather than by design.
     */
    bool ready() const
    {
        switch (backend) {
        case dl_backend::Backend::Ort: return ort_session != nullptr;
        case dl_backend::Backend::Dnn: return !net.empty();
        case dl_backend::Backend::OpenVino: return ov != nullptr;
        case dl_backend::Backend::None: break;
        }
        return false;
    }
};


extern std::unique_ptr<DNNModel> dl_classify_model_1;


struct dl_polar_cropping_scaling_19oct_args{

     bool ok_nok_class = false;
    int thresh1_val = 235;///< Threshold value for slot detection.
     double expected_rad = 540;///< Expected radius of the circular slot.
     double min_defect_area=200;///< Minimum area for detecting a defect.
     int thresh_circle_val=20; ///< Threshold value for circle detection.
     int offset_high = 5;///< High offset value.
     int offset_low = 100;///< Low offset value.
     int dilate_size = 3;///< Size of the dilation kernel.
     bool do_inverse=0;
     int padding = 10;
     bool cir_inv=0;
     bool do_centriod=1;
     int centriod_shift=-1;
     bool display=1;



    int line_thickness = 2;
    int do_preprocessing = -1;
    int outer_offset = -1;
    int inner_offset = -1;
    double start_width = -1;
    int min_area = 100;
    int span_entire_y = 0;
    double conf_threshold = 0.5;
    int crop_by_radius = -1;
    double crop_by_padding = -1;
    int do_postprocessing = -1;
    int max_color = 1;
    bool img_save=0;

    Mat cropped_img_rtf;

    int thresh_2_val=138;
    int threshold=138;

    int lt = 4;
    Point text_start_pt = Point(25,100);
    int text_line_i = 0;
    int text_line_spacing_y = -1;
    int markerSize = -1;
    int markerthickness = -1;
    double fontScale =  -1;
    int fontthickness = -1;

    ~dl_polar_cropping_scaling_19oct_args() {
        cropped_img_rtf.release();
    }

};

double dl_classify_model_1_caller(Mat _img, Rect rt, common_variables1_args &camera_info1, Mat &OverlayImage, features *ftri, bool &decision, bool is_calib, int frame_idx);

void print_it(string name, int val);

void display_img(string window_name, Mat img, Size size = Size(600, 600));

void print_size(string im_name, Mat img);
void print_min_max(string name,Mat msk);

void get_current_program_info(dl_nvidia_classification_archive_struct *&info1_out, features *ftri, bool is_calib, int frame_idx);


extern string xmlSnippet;



void load_cls_model_from_path(const QString &ftr_type, String model_path);


bool is_model_loadedAfterAddingtoOSM(std::unique_ptr<DNNModel> &net, Mat &OverlayImage, features *ftri, bool &decision, bool is_calib);



// close fn headers inside name space EOF NAMESPACE
}
class dl_nvidia_classification {
public:
    dl_nvidia_classification(){



                sv_func_map.insert(make_pair("dl_classify_model_1", &ns_dl_nvidia_classification::dl_classify_model_1_caller ));



//        //aug12partpartcpath



//         ----Step 4 : store the xml snippets below
// If you want to control certain parameters, you can connect it to the respective callers. if you don't want extra features, you can Turn reduce the parameters by changing the T2 value to desired level.
        // expa
        ns_dl_nvidia_classification::xmlSnippet =
            dl_engine_catalog::with_engine_switch(
                dl_engine_catalog::with_quantize_switch(R"XML(
<feature
  name="dl_classify_model_1"
  Type="dl_classify_model_1"
  index="1"
  Active="1"

  widgetT1="0"
  widgetT2="6"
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
  PanelHelp1="The trained classification model this feature runs. Each feature has its own, so several classification features can judge different things with different models.&#10;&#10;Upload the .zip exactly as Qualviz&apos;s Download Model gives it, or the folder it unpacks to (pick it under model folder), or a bare .onnx file. Upload the zip or the folder, not the .onnx alone: the files beside the model are what carry its class names (class_category_info.json) and its preprocessing (preprocessing.json). The model is loaded the next time the feature runs - the first frame after an upload takes longer while it loads - and replaced the same way.&#10;&#10;CLASS OUTPUTS: a classifier gives the part ONE class per frame. After an upload you are asked what each class means. A frame read as a NOK class fails the part; an OK class passes it; an IGNORE class is not judged at all, which is how a class the model reports but you do not care about is kept out of the verdict. The choices are saved with the feature and apply to calibration and run mode alike; change them any time with Assign outputs. A Qualviz zip brings the outputs chosen at download as the starting point and the class names with them; a bare .onnx lists its classes as Class 1, Class 2... all NOK.&#10;&#10;Until a model loads, every part FAILS and the overlay says why.&#10;&#10;QUANTIZED COPY: a smaller, faster version of the model you uploaded, generated on this board. Turn on &quot;Generate a quantized copy&quot;, choose a precision and press Quantize. The bar then shows which copy is building and how far it has got, and says so when it is built.&#10;&#10;ORT INT8 STATIC - eight-bit weights and activations, and the one worth trying here: on the 512x512 classifier measured on this board it ran about twice as fast as FP32, where half precision gained nothing. It needs images first: 20 to 60 frames of real parts through this feature&apos;s ROI, good and bad, taken with the lighting the line runs. The ranges it measures from them are what the eight bits are spread over, so images that do not look like production give a model that does not judge like production. Choose the frames and press Quantize - one press sends them and starts the build. Generating takes a few minutes and uses the whole board; inspection keeps running but is slower meanwhile.&#10;&#10;ORT FP16 - half precision. No calibration images needed, takes seconds. On a Pi it is often NO faster than FP32, and sometimes slower, because the CPU has no half-precision kernels and ONNX Runtime casts around them; the measured speedup is shown so you can see which it is on your model.&#10;&#10;Either way the copy is used for inspection as soon as it is ready, and the original stays on disk - switch the copy off to go back to it. QUANTIZATION IS LOSSY: the class scores move, so recheck the outputs you assigned on known good and bad parts afterwards. The largest output difference measured against FP32 is reported with the result.&#10;&#10;Upload a new model and its old quantized copy is ignored, not reused - generate it again for the new model."

  Panel2="Detection"
  PanelEnable2=""
  PanelHelp2="CONFIDENCE: the class is only accepted if the model reaches this, in percent. Below it the frame is treated as unreadable and the part FAILS, rather than being judged on a guess.&#10;&#10;MIN DEFECT AREA and DISPLAY are carried over from the shared detection settings; DISPLAY opens the intermediate images while you are setting the feature up and should be off on a running line.&#10;&#10;JUDGE: the feature&apos;s value is the number of NOK readings - 0 or 1, because a classifier gives one class per frame. Min 0 / Max 0 fails the part on any NOK class."

  Panel3="Part masking"
  PanelEnable3="free"
  PanelHelp3="Only used when the model was trained on a masked part and its preprocessing file sits beside it. Without that file these three do nothing.&#10;&#10;THRESHOLD separates the part from the background; the part&apos;s outline is then traced, everything outside it blanked, and the part cropped square before the model sees it.&#10;&#10;OFFSET HIGH pushes the traced outline outwards, in pixels, so the part&apos;s edge is not cut off. OFFSET LOW pulls the inner hole of a hollow part inwards (negative values) for the same reason.&#10;&#10;Set them to match what the model was trained with."

  Label1="Confidence (%)"
  cParam1="60"  cParamLL1="0"     cParamHL1="100"
  Group1="Detection"

  Label2="Min defect area (px)"
  cParam2="20"  cParamLL2="0"     cParamHL2="100000"
  Group2="Detection"

  Label3="Display"
  cParam3="0"   cParamLL3="0"     cParamHL3="1"
  Group3="Detection"

  Label4="Threshold"
  cParam4="30"  cParamLL4="0"     cParamHL4="255"
  Group4="Part masking"

  Label5="Offset low"
  cParam5="0"   cParamLL5="-1500" cParamHL5="1"
  Group5="Part masking"

  Label6="Offset high"
  cParam6="0"   cParamLL6="0"     cParamHL6="1500"
  Group6="Part masking"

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
)XML",
                    "classification"),
                "classification");
        sv_deep_learning_section::add(ns_dl_nvidia_classification::xmlSnippet);

    }
};
//static dl_nvidia_classification dl_nvidia_classification_dummy;



extern dl_nvidia_classification_archive_struct dl_nvidia_classification_calib_archive_arr[NoOfCamera_for_subprogram];
extern dl_nvidia_classification_archive_struct dl_nvidia_classification_infer_archive_arr[NoOfParts_for_subprogram];





#endif // DL_NVIDIA_CLASSIFY_H



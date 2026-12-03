#ifndef DL_NVIDIA_ANOMALY_H
#define DL_NVIDIA_ANOMALY_H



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


struct dl_nvidia_anomaly_archive_struct{

    // ----Step 5 : declare the instances of strucutres you declared above, make sure to prepend namespace before using ::

};


namespace ns_dl_nvidia_anomaly{

// extern to access vars in nea by dl_cpp files



void initialize_global_ort();
// Global ONNX Runtime environment + options (shared by all models)
extern Ort::Env              GLOBAL_ENV;
extern Ort::SessionOptions   GLOBAL_OPTS;


// ----Step 1 : declare your structures here

/*
 * One anomaly model, loaded into whichever engine runs it faster.
 *
 * It was ORTModel, holding an Ort::Session BY VALUE and building it in the
 * constructor, so the only way to change the model was to destroy the whole
 * object and the only possible engine was ONNX Runtime. Both engines now have
 * a place here and `backend` says which one is live; the loser is released at
 * load, so a model costs one engine's memory and not two. See
 * src/vision/dl/BackendRace.h for how the winner is picked.
 */
struct AnomalyModel {
    std::unique_ptr<Ort::Session> ort_session;
    cv::dnn::Net net;                          // OpenCV dnn
    /*
     * OpenVINO's compiled model, behind an opaque pointer so this header does
     * not pull in ov/*.hpp -- see src/vision/dl/OpenvinoEngine.h. Null unless
     * `backend` is OpenVino.
     */
    std::shared_ptr<dl_openvino::Session> ov;
    dl_backend::Backend backend = dl_backend::Backend::None;

    std::mutex mtx;
    int num_classes = 1;

    // What the race measured, for the journal: -1 when that engine never ran.
    double ov_ms = -1.0;
    double dnn_ms = -1.0;
    double ort_ms = -1.0;
    std::string engine_note;

    /*
     * The model's own tensor names and which output is which, read off the
     * graph at load time.
     *
     * These were hardcoded to anomalib's "input" and
     * {"pred_score", "pred_label", "anomaly_map", "pred_mask"}, which fail at
     * Run() on a model any other exporter produced -- and the operator now
     * uploads the file, so the names are no longer ours to assume.
     *
     * `score_out` and `map_out` index `output_names`. Only the map decides
     * anything: the verdict comes from contours found in it. The score is
     * logged.
     */
    std::string input_name = "input";
    std::vector<std::string> output_names;
    int score_out = -1;
    int map_out   = -1;

    /*
     * The anomaly map's real height and width.
     *
     * The map used to be wrapped as cv::Mat(256, 256, CV_32F, ptr) whatever
     * the model's size actually was, while the size itself came from the
     * first three characters of the file NAME. A 224x224 model therefore read
     * 65536 floats out of a 50176-float tensor on every single frame -- 60 kB
     * past the end of the buffer, into whatever followed it.
     */
    int map_h = 0;
    int map_w = 0;

    int img_size = 224;
    int channels = 3;
    int thresh = 0;
    string thresh_type;
    bool fithull = false;
    bool isHollow = false;
    bool withBackground = false;
    int contIdx = 0;
    int offsetLow = 0;
    int offsetHigh = 0;
    bool do_preprocessing = false;
    string step_type;

    // Whether this model can actually be inspected with.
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

extern std::unique_ptr<AnomalyModel> dl_anomaly_model_1;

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


void print_it(string name, int val);

void display_img(string window_name, Mat img, Size size = Size(600, 600));

void print_size(string im_name, Mat img);
void print_min_max(string name,Mat msk);

void get_current_program_info(dl_nvidia_anomaly_archive_struct *&info1_out, features *ftri, bool is_calib, int frame_idx);

void load_anomaly_model(string onnx_path,const QString& ftr_str_name, std::unique_ptr<AnomalyModel> &exec_net);


void load_anomaly_model_from_path(const QString &ftr_type, String model_path);


extern string xmlSnippet;

double dl_anomaly_model_1_caller(Mat _img, Rect rt, common_variables1_args &camera_info1, Mat &OverlayImage, features *ftri, bool &decision, bool is_calib, int frame_idx);



// close fn headers inside name space EOF NAMESPACE
}
class dl_nvidia_anomaly {
public:
    dl_nvidia_anomaly(){

     ns_dl_nvidia_anomaly::initialize_global_ort();

    sv_func_map.insert(make_pair("dl_anomaly_model_1", &ns_dl_nvidia_anomaly::dl_anomaly_model_1_caller ));

        ns_dl_nvidia_anomaly::xmlSnippet =
            dl_engine_catalog::with_engine_switch(R"XML(
<feature
  name="dl_anomaly_model_1"
  Type="dl_anomaly_model_1"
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
  PanelHelp1="The trained anomaly model this feature runs. Each feature has its own, so several anomaly features can watch different things with different models.&#10;&#10;Upload the .zip exactly as Qualviz&apos;s Download Model gives it, or the folder it unpacks to (pick it under model folder), or a bare .onnx file. Upload the zip or the folder, not the .onnx alone: the files beside the model are what carry its class names (class_category_info.json) and its preprocessing (preprocessing.json). The model is loaded the next time the feature runs - the first frame after an upload takes longer while it loads - and replaced the same way.&#10;&#10;CLASS OUTPUTS: an anomaly model marks regions by class. After an upload you are asked what each class means for the part. NOK classes are counted - that count is what Min and Max judge. OK classes are drawn and labelled but never fail the part. IGNORE classes are not looked at. The choices are saved with the feature and apply to calibration and run mode alike; change them any time with Assign outputs. A Qualviz zip brings the outputs chosen at download as the starting point and the class names with them; a bare .onnx lists its classes as Class 1, Class 2... all NOK.&#10;&#10;Until a model loads, every part FAILS and the overlay says why."

  Panel2="Detection"
  PanelEnable2=""
  PanelHelp2="What counts as an anomalous region.&#10;&#10;CONFIDENCE: a region is kept only if the model&apos;s average confidence over it reaches this, in percent. Raise it to drop doubtful marks, lower it if real defects are missed.&#10;&#10;MIN DEFECT AREA: regions smaller than this, in pixels of the ROI, are ignored.&#10;&#10;DISPLAY opens the intermediate images while you are setting the feature up; leave it off on a running line. SAVE IMAGES writes each inspected crop to disk - for collecting training data, not for production.&#10;&#10;JUDGE: the feature&apos;s value is the NUMBER of NOK regions, checked against Min and Max. 0 and 0 fail a part with any NOK region."

  Panel3="Part masking"
  PanelEnable3="free"
  PanelHelp3="Only used when the model was trained on a masked part and its preprocessing file sits beside it. Without that file these two do nothing.&#10;&#10;THRESHOLD separates the part from the background; the part&apos;s outline is then traced, everything outside it blanked, and the part cropped square before the model sees it.&#10;&#10;OFFSET LOW pulls the inner hole of a hollow part inwards (negative values) so the part&apos;s edge is not cut off.&#10;&#10;There is no outward offset here: this model&apos;s pipeline fixes it at 0, so a control for it would do nothing.&#10;&#10;Set them to match what the model was trained with."

  Label1="Confidence (%)"
  cParam1="60"  cParamLL1="0"     cParamHL1="100"
  Group1="Detection"

  Label2="Min defect area (px)"
  cParam2="20"  cParamLL2="0"     cParamHL2="100000"
  Group2="Detection"

  Label3="Display"
  cParam3="0"   cParamLL3="0"     cParamHL3="1"
  Group3="Detection"

  Label4="Save images"
  cParam4="0"   cParamLL4="0"     cParamHL4="1"
  Group4="Detection"

  Label5="Threshold"
  cParam5="30"  cParamLL5="0"     cParamHL5="255"
  Group5="Part masking"

  Label6="Offset low"
  cParam6="0"   cParamLL6="-1500" cParamHL6="1"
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
)XML", "anomaly");
        sv_deep_learning_section::add(ns_dl_nvidia_anomaly::xmlSnippet);

    }
};
//static dl_nvidia_anomaly dl_nvidia_anomaly_dummy;



extern dl_nvidia_anomaly_archive_struct dl_nvidia_anomaly_calib_archive_arr[NoOfCamera_for_subprogram];
extern dl_nvidia_anomaly_archive_struct dl_nvidia_anomaly_infer_archive_arr[NoOfParts_for_subprogram];





#endif // DL_NVIDIA_CLASSIFY_H



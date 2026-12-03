#include "DnnGuard.h"   // VisionInspectionWizard
#include "dl_nvidia_anomaly.h"
#include "OrtDevice.h"
#include "ModelClasses.h"
#include <fstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <dirent.h>
#include <algorithm> // std::max, for the Min/Max verdict
#include <utility> // for std::pair
#include <nlohmann/json.hpp>  // for JSON, or you can build manually
dl_nvidia_anomaly_archive_struct dl_nvidia_anomaly_calib_archive_arr[NoOfCamera_for_subprogram];
dl_nvidia_anomaly_archive_struct dl_nvidia_anomaly_infer_archive_arr[NoOfParts_for_subprogram];
using json = nlohmann::json;
using namespace std;

namespace ns_dl_nvidia_anomaly
{



// Initialize global environment and options
Ort::Env GLOBAL_ENV(ORT_LOGGING_LEVEL_WARNING, "anomaly");
Ort::SessionOptions GLOBAL_OPTS;

std::unique_ptr<AnomalyModel> dl_anomaly_model_1;
string xmlSnippet;

//int8 model changes on rpi start
//void initialize_global_ort()
//{
//    if( cv::cuda::getCudaEnabledDeviceCount() > 0) {
//    GLOBAL_OPTS.SetIntraOpNumThreads(4);
//    GLOBAL_OPTS.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

//    OrtCUDAProviderOptions cuda_options;
//    cuda_options.device_id = 0;
//    cuda_options.arena_extend_strategy = 0;
//    cuda_options.gpu_mem_limit = SIZE_MAX;
//    cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
//    cuda_options.do_copy_in_default_stream = 1;

//    GLOBAL_OPTS.AppendExecutionProvider_CUDA(cuda_options);
//    }
//}

void initialize_global_ort()
{
    // Remove ALL CUDA code — Pi 4 has no CUDA
    GLOBAL_OPTS.SetIntraOpNumThreads(3);
    GLOBAL_OPTS.SetInterOpNumThreads(1);
    GLOBAL_OPTS.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    GLOBAL_OPTS.AddConfigEntry("session.memory.enable_memory_arena_shrinkage", "cpu:0");
}
//int8 model changes on rpi end



void display_img(string window_name, Mat img, Size size)
{
    (void)window_name;
    (void)img;
    (void)size;
}


void print_it(string name, int val)
{
    cout << name << val << endl;
}


enum ftri_mode
{
    OUTPUT_MM = 1,
    OUTPUT_PIX = 2,
    OUTPUT_TRUE_FALSE = 3
};

void print_size(string im_name, Mat img)
{
    Size imgsz = img.size();
    cout << endl
            << im_name << ": w:h = " << imgsz.width << ":" << imgsz.height
            << " | channels: " << img.channels() << endl;
}
int set_ftri_mparams_in_mm(double output_val, features *ftri, bool &decision, bool is_calib)
{

    double Width = output_val;
    ftri->mParam[0] = double(Width);
    if (is_calib)
    {
        ftri->iParam[2] = ftri->mParam[0];
    }
    if (abs(ftri->iParam[2]) > 0)
    {
        ftri->mParam[1] = (ftri->mParam[0] * ftri->cParam[0]) / ftri->iParam[2];
    }
    else
    {
        ftri->mParam[1] = 0;
    }
    if (ftri->mParam[1] < ftri->min || ftri->mParam[1] > ftri->max)
    {
        ftri->decision = false;
        decision = false;
        ftri->defectCount++;
    }
    else
    {
        ftri->decision = true;
    }
    return 1;
}


void saveImageWithTimestamp(const cv::Mat &image, const std::string &folderPath, int code_out)
{
    // Get current time
    std::time_t now = std::time(nullptr);
    std::tm *now_tm = std::localtime(&now);

    std::string finalFolderPath;
    if (code_out == 0)
    {
        finalFolderPath = folderPath + "_FAIL";
    }
    else
    {
        finalFolderPath = folderPath + "_PASS";
    }

    std::cout << "output_path" << finalFolderPath << std::endl;

    // Create directory if not exists
    struct stat st = {0};
    if (stat(finalFolderPath.c_str(), &st) == -1)
    {
        mkdir(finalFolderPath.c_str(), 0755);
    }

    // Count existing images in the directory
    int imageCount = 0;
    DIR *dir = opendir(finalFolderPath.c_str());
    if (dir)
    {
        struct dirent *entry;
        while ((entry = readdir(dir)) != nullptr)
        {
            if (entry->d_type == DT_REG)
            {
                std::string fname = entry->d_name;
                if (fname.size() > 4 &&
                    (fname.substr(fname.size() - 4) == ".jpg" ||
                        fname.substr(fname.size() - 4) == ".png"))
                {
                    ++imageCount;
                }
            }
        }
        closedir(dir);
    }

    // Get hundredths of a second
    //    struct timeval tv;
    //    gettimeofday(&tv, nullptr);
    //    int hundredths = tv.tv_usec / 10000;

    // Compose timestamped + counted filename
    std::ostringstream filename;
    filename << std::put_time(now_tm, "%b%d")
                << "_" << (imageCount + 1) << ".jpg";

    std::string output_path = finalFolderPath + "/" + filename.str();
    std::cout << "output_path" << output_path << std::endl;
    cv::imwrite(output_path, image);
}

string getCurrentTimestamp()
{
    auto now = chrono::system_clock::now();
    auto now_ms = chrono::duration_cast<chrono::milliseconds>(now.time_since_epoch()) % 1000;
    time_t t = chrono::system_clock::to_time_t(now);
    tm local_tm = *localtime(&t);

    stringstream ss;
    ss << put_time(&local_tm, "%Y%m%d_%H%M%S");             // Format: YYYYMMDD_HHMMSS
    ss << "_" << setw(3) << setfill('0') << now_ms.count(); // Append milliseconds
    return ss.str();
}

int set_ftri_mparams_in_pixel(double output_val, features *ftri, bool &decision, bool is_calib)
{

    double Width = output_val;
    ftri->mParam[0] = double(Width);
    ftri->mParam[1] = ftri->mParam[0];
    if (ftri->mParam[1] < ftri->min || ftri->mParam[1] > ftri->max)
    {
        ftri->decision = false;
        decision = false;
        ftri->defectCount++;
    }
    else
    {
        ftri->decision = true;
    }
    return 1;
}

int set_ftri_mparams_as_true_false(double output_val, features *ftri, bool &decision, bool is_calib)
{

    double Width = output_val;
    ftri->mParam[0] = double(Width);
    ftri->mParam[1] = double(Width);
    if (ftri->mParam[1] <= 0)
    {
        ftri->decision = false;
        decision = false;
        ftri->defectCount++;
    }
    else
    {
        ftri->decision = true;
    }
    return 1;
}

/*
 * THE VERDICT: the number of NOK regions against this feature's own Min and
 * Max, which is what the Detection panel's help promises ("0 and 0 fail a
 * part with any NOK region") and what segmentation does with the same count.
 *
 * It is NOT set_ftri_mparams_as_true_false, which this used to go through.
 * That one fails a part whose value is <= 0 -- a rule for features whose
 * value is a measured size -- so applied to a COUNT of anomalous regions it
 * was exactly inverted: a part with no anomaly at all (count 0) FAILED, and
 * a part with anomalies (count 1 or more) PASSED. A false FAIL costs one
 * inspection; a false PASS ships a wrong part.
 */
void judge_nok_count(features *ftri, int count, bool &decision)
{
    if (ftri->mParam.size() > 1) {
        ftri->mParam[0] = double(count);
        ftri->mParam[1] = double(count);
    }
    const double lo = ftri->min;
    const double hi = std::max(ftri->min, ftri->max);
    const bool ok = double(count) >= lo && double(count) <= hi;
    ftri->decision = ok;
    if (!ok) {
        decision = false;
        ftri->defectCount++;
    }
}

/*
 * A part NOTHING judged: no model, or an exception. Never a pass, and never
 * judged against Min/Max either -- a feature with Min 1 would otherwise let
 * a part nothing looked at through.
 */
void judge_not_inspected(features *ftri, bool &decision)
{
    if (ftri->mParam.size() > 1) {
        ftri->mParam[0] = -1.0;
        ftri->mParam[1] = -1.0;
    }
    ftri->decision = false;
    decision = false;
    ftri->defectCount++;
}

int set_ftri_mparams(double output_val, features *ftri, bool &decision, bool is_calib, int mode)
{

    if (mode == OUTPUT_MM)
    {
        set_ftri_mparams_in_mm(output_val, ftri, decision, is_calib);
    }
    else if (mode == OUTPUT_PIX)
    {
        set_ftri_mparams_in_pixel(output_val, ftri, decision, is_calib);
    }
    else if (mode == OUTPUT_TRUE_FALSE)
    {
        set_ftri_mparams_as_true_false(output_val, ftri, decision, is_calib);
    }
    else
    {
        set_ftri_mparams_as_true_false(output_val, ftri, decision, is_calib);
    }

    return 1;
}

void get_current_program_info(dl_nvidia_anomaly_archive_struct *&info1_out, features *ftri, bool is_calib, int frame_idx)
{

    if (is_calib)
    {
        int idx = ftri->cam_id - 1;
        if (idx >= NoOfCamera_for_subprogram)
        {
            cout << "dl_nvidia_anomaly error : idx >= NoOfCamera_for_subprogram" << endl;
            idx = 0;
        }
        info1_out = &dl_nvidia_anomaly_calib_archive_arr[idx];
    }
    else
    {
        int idx = frame_idx;
        if (idx >= NoOfParts_for_subprogram)
        {
            cout << "dl_nvidia_anomaly error : idx >= NoOfParts_for_subprogram" << endl;
            idx = 0;
        }
        info1_out = &dl_nvidia_anomaly_infer_archive_arr[idx];
    }

    return;
}

// Step 1 : start the declaration of your caller
// talbros partA and partC Aug13 2onxx models feature  number is 6=double washer image and 7=single washer image


// Optional: expand contour by offset distance
// Optional: expand contour by offset distance
vector<Point> expandContour(const vector<Point> &contour, double offset)
{
    vector<Point> expanded;
    if (contour.empty())
        return expanded;

    // Compute centroid using moments
    Moments m = moments(contour);
    if (m.m00 == 0)
        return contour; // avoid division by zero

    double cx = m.m10 / m.m00;
    double cy = m.m01 / m.m00;

    for (const auto &pt : contour)
    {
        double dx = pt.x - cx;
        double dy = pt.y - cy;
        double dist = sqrt(dx * dx + dy * dy);
        if (dist > 0)
        {
            double scale = (dist + offset) / dist;
            expanded.push_back(Point(cvRound(cx + dx * scale), cvRound(cy + dy * scale)));
        }
        else
        {
            expanded.push_back(Point(cvRound(cx), cvRound(cy)));
        }
    }
    return expanded;
}

void print_min_max(string name,Mat msk) {
    double minVal, maxVal;
    cv::minMaxLoc(msk, &minVal, &maxVal);
    std::cout << "name : " << name << "min: " << minVal << ", max: " << maxVal << std::endl;
}

Mat apply_preprocessing(Mat img_roi,
                        Mat &mask,
                        int thresh,
                        string thresh_type,
                        int offsetHigh,
                        int offsetLow,
                        int contIdx,
                        bool isHollow,
                        bool fitHull,
                        bool withBackground,
                        Rect &bbox_out,
                        bool display)
{
    // Convert to grayscale
    Mat gray;
    if (img_roi.channels() > 1)
    {
        cvtColor(img_roi, gray, COLOR_BGR2GRAY);
    }
    else
    {
        gray = img_roi.clone();
    }

    // Threshold
    Mat thresh_img;
    if (thresh_type == "BINARY")
    {
        threshold(gray, thresh_img, thresh, 255, THRESH_BINARY);
    }
    else
    {
        int inv_thresh = thresh;
        threshold(gray, thresh_img, inv_thresh, 255, THRESH_BINARY_INV);
    }
    if (display)
        display_img("thresh_img", thresh_img);
    // Find contours
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(thresh_img, contours, hierarchy, RETR_TREE, CHAIN_APPROX_SIMPLE);

    if (contours.empty())
    {
        return img_roi.clone();
    }

    // Filter contours
    vector<tuple<double, int, vector<Point>>> filtered;
    // small area filter
    const double min_area = 100.0;
    for (int i = 0; i < contours.size(); i++)
    {
        Rect bbox = boundingRect(contours[i]);
        // ignoring border contours
        if (bbox.x <= 0 || bbox.y <= 0 ||
            bbox.x + bbox.width >= thresh_img.cols - 1 ||
            bbox.y + bbox.height >= thresh_img.rows - 1)
            continue;

        double area = contourArea(contours[i]);
        if (area >= min_area)
            filtered.push_back({area, i, contours[i]});
    }

    if (filtered.empty())
    {
        return img_roi.clone();
    }

    // Sort contours by area
    sort(filtered.begin(), filtered.end(),
            [](auto &a, auto &b)
            { return get<0>(a) > get<0>(b); });


    if (contIdx < 0 || contIdx >= filtered.size())
        return img_roi.clone();

    // Get parent contour
    int parent_idx = get<1>(filtered[contIdx]);
    vector<Point> parent_contour = contours[parent_idx];
    if (parent_contour.empty())
        return img_roi.clone();
    if (offsetHigh != 0)

        parent_contour = expandContour(parent_contour, offsetHigh);
    if (fitHull)
    {
        std::vector<cv::Point> parent_hull;          // separate container for hull
        cv::convexHull(parent_contour, parent_hull); // compute hull
        parent_contour = parent_hull;                // assign hull back to contour
    }

    mask = Mat::zeros(img_roi.size(), CV_8UC1);
    drawContours(mask, vector<vector<Point>>{parent_contour}, -1, Scalar(255), FILLED);
    // bounding box for zooming-in image

    // Hollow region (largest child contour)
    if (isHollow && !hierarchy.empty())
    {
        double max_child_area = 0;
        int child_idx = -1;
        for (int i = 0; i < contours.size(); i++)
        {
            if (hierarchy[i][3] == parent_idx)
            {
                double area = contourArea(contours[i]);
                if (area > max_child_area)
                {
                    max_child_area = area;
                    child_idx = i;
                }
            }
        }
        if (child_idx != -1)
        {
            vector<Point> child_contour = contours[child_idx];
            if (child_contour.empty())
                return img_roi.clone();

            if (offsetLow != 0)
                child_contour = expandContour(child_contour, offsetLow);
            if (fitHull)
            {
                std::vector<cv::Point> child_hull;         // separate container for hull
                cv::convexHull(child_contour, child_hull); // compute hull
                child_contour = child_hull;                // assign hull back to contour
            }
            drawContours(mask, vector<vector<Point>>{child_contour}, -1, Scalar(0), FILLED);
        }
    }

    // Apply mask
    Mat img_masked;
    bitwise_and(img_roi, img_roi, img_masked, mask);
    if (display)
        display_img("img_masked", img_masked);
    // Add background if required
    if (withBackground)
    {
        Mat mask_inv, background;
        bitwise_not(mask, mask_inv);
        bitwise_and(img_roi, img_roi, background, mask_inv);
        add(img_masked, background, img_masked);
    }
    //       In mask add 10 % padding , make sqaure and get coords and apply it on the img_masked

    // --- NEW CODE START ---
    // 1. Find non-zero points in mask
    vector<Point> nonZeroPts;
    findNonZero(mask, nonZeroPts);

    if (!nonZeroPts.empty())
    {
        // 2. Get tight bounding box
        Rect bbox = boundingRect(nonZeroPts);

        // 3. Add 10% padding
        int padX = int(bbox.width * 0);
        int padY = int(bbox.height * 0);

        int x = bbox.x - padX;
        int y = bbox.y - padY;
        int w = bbox.width + 2 * padX;
        int h = bbox.height + 2 * padY;

        // 4. Make square
        int side = max(w, h);
        int centerX = x + w / 2;
        int centerY = y + h / 2;

        x = centerX - side / 2;
        y = centerY - side / 2;

        // 5. Clamp to image boundaries
        x = max(x, 0);
        y = max(y, 0);

        if (x + side > img_masked.cols)
        {
            side = img_masked.cols - x;
        }
        if (y + side > img_masked.rows)
        {
            side = img_masked.rows - y;
        }

        bbox_out = Rect(x, y, side, side);

        // 6. Crop the masked image using padded square bbox
        img_masked = img_masked(bbox_out);
    }
    // --- NEW CODE END ---

    return img_masked;
}



//int8 model changes on rpi start

//void load_anomaly_model_in_memory(string onnx_path, int inf_port,std::unique_ptr<AnomalyModel>& exec_net, bool USE_API = true)
//{
//    cout << " onnx_path :" << onnx_path << endl;
//    size_t pos = onnx_path.find_last_of("/\\");
//    string filename = (pos == string::npos) ? onnx_path : onnx_path.substr(pos + 1);

//    int num_classes;
//    try
//    {
//        num_classes = (std::stoi(filename.substr(4, 1)) == 2) ? 2 : 1;
//    }
//    catch (...)
//    {
//        num_classes = 1;
//    }

//    exec_net->num_classes = num_classes; // assuming this member exists
//    cout << "num_classes : " << num_classes << endl;
//    struct stat st = {0};
//    cout << "filename : " << filename << endl;
//    int channels = 3;
//    exec_net->channels = channels;
//    // image size from first 3 chars
//    int im_s = stoi(filename.substr(0, 3));
//    exec_net->img_size = im_s;
//    std::string dir_path = onnx_path.substr(0, onnx_path.find_last_of("/\\"));
//    std::string prep_file_path;

//    DIR *dir = opendir(dir_path.c_str());
//    if (dir)
//    {
//        struct dirent *entry;
//        while ((entry = readdir(dir)) != nullptr)
//        {
//            if (std::strcmp(entry->d_name, "preprocessing.json") == 0)
//            {
//                prep_file_path = dir_path + "/preprocessing.json";
//                break;
//            }
//        }
//        closedir(dir);
//    }
//    cout << "prep_file_path :" << prep_file_path << endl;
//    if (!prep_file_path.empty())
//    {
//        std::ifstream ifs(prep_file_path);
//        if (ifs.is_open())
//        {
//            try
//            {
//                json prep_json;
//                ifs >> prep_json;
//                if (prep_json.contains("thresh"))
//                {
//                    exec_net->do_preprocessing = true;
//                    exec_net->thresh = prep_json.value("thresh", 0);
//                    exec_net->offsetLow = prep_json.value("offsetLow", 0);
//                    exec_net->offsetHigh = prep_json.value("offsetHigh", 0);

//                    // some params are mando from json
//                    exec_net->isHollow = prep_json.value("isHollow", false);
//                    exec_net->thresh_type = prep_json.value("thresh_type", "");
//                    cout << "exec_net->thresh_type" << exec_net->thresh_type << endl;
//                    exec_net->fithull = prep_json.value("fitHull", false);
//                    exec_net->contIdx = prep_json.value("contIdx", 0);
//                    exec_net->withBackground = prep_json.value("withBackground", false);
//                }
//                else
//                {
//                    exec_net->do_preprocessing = false;
//                }
//            }
//            catch (const std::exception &e)
//            {
//                std::cerr << "Failed to parse preprocessing.json: " << e.what() << std::endl;
//            }
//        }
//        else
//        {
//            exec_net->do_preprocessing = false;
//        }
//    }
//    else
//    {
//        exec_net->do_preprocessing = false;
//    }
//    // 1st infernce
//    int img_type = CV_32FC3;
//    Mat zero_im = Mat::zeros(im_s,im_s,img_type);
//    zero_im.convertTo(zero_im, CV_32F, 1.0 / 255.0);

//    // CHW blob
//    cv::Mat blob;
//    cv::dnn::blobFromImage(zero_im, blob);

//    std::vector<int64_t> input_shape = {1, channels, im_s, im_s};
//    Ort::AllocatorWithDefaultOptions allocator;

//    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
//                OrtAllocatorType::OrtArenaAllocator,
//                OrtMemType::OrtMemTypeDefault
//                );

//    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
//                mem_info,
//                (float*)blob.data,
//                blob.total(),
//                input_shape.data(),
//                input_shape.size()
//                );
//    const char* input_names[]  = {"inpt.1"};
//    const char* output_names[] = {"anomaly_map"};
//    Ort::Value output_tensor(nullptr);
//    // run once (output ignored)
//    auto outputs = exec_net->session.Run(
//                Ort::RunOptions{nullptr},
//                input_names, &input_tensor, 1,
//                output_names, 1
//                );

//}

/*
 * `wanted` is the engine the recipe asked for (sParam[2]); Backend::None means
 * no preference, which races them exactly as this always did.
 */
void load_anomaly_model_in_memory(string onnx_path, int inf_port,
                                   std::unique_ptr<AnomalyModel>& exec_net,
                                   bool USE_API = true,
                                   dl_backend::Backend wanted = dl_backend::Backend::None)
{
    cout << "onnx_path :" << onnx_path << endl;

    size_t pos = onnx_path.find_last_of("/\\");
    string filename = (pos == string::npos) ? onnx_path : onnx_path.substr(pos + 1);

    /*
     * Input size and class count, from the file NAME.
     *
     * The donor's convention: "224_1_whatever.onnx" is 224x224. It held when
     * a developer put the file on the machine by hand; it does not hold now
     * the operator uploads the model through the UI, where the file is called
     * whatever the person who trained it called it.
     *
     * A guess only -- the real values are read off the model's own tensor
     * shapes below. The guess still has to survive a name it cannot parse:
     * `stoi` threw out of this function on anything not starting with three
     * digits, past the caller's try/catch, and took the inspection down.
     */
    int num_classes = 1;
    try { num_classes = (std::stoi(filename.substr(4, 1)) == 2) ? 2 : 1; }
    catch (...) { num_classes = 1; }

    exec_net->num_classes = num_classes;
    cout << "num_classes : " << num_classes << endl;

    int channels = 3;
    exec_net->channels = channels;

    int im_s = 224;
    try {
        const int parsed = std::stoi(filename.substr(0, 3));
        if (parsed >= 32 && parsed <= 4096)
            im_s = parsed;
        else
            cout << "Model name gives an input size of " << parsed
                 << ", which is not credible; using " << im_s
                 << " until the model says otherwise" << endl;
    } catch (...) {
        cout << "Model name does not carry an input size; using " << im_s
             << " until the model says otherwise" << endl;
    }
    exec_net->img_size = im_s;

    // preprocessing.json loading — unchanged from your existing code
    std::string dir_path = onnx_path.substr(0, onnx_path.find_last_of("/\\"));
    std::string prep_file_path;
    DIR *dir = opendir(dir_path.c_str());
    if (dir) {
        struct dirent *entry;
        while ((entry = readdir(dir)) != nullptr) {
            if (std::strcmp(entry->d_name, "preprocessing.json") == 0) {
                prep_file_path = dir_path + "/preprocessing.json";
                break;
            }
        }
        closedir(dir);
    }
    cout << "prep_file_path :" << prep_file_path << endl;
    if (!prep_file_path.empty()) {
        std::ifstream ifs(prep_file_path);
        if (ifs.is_open()) {
            try {
                json prep_json;
                ifs >> prep_json;
                if (prep_json.contains("thresh")) {
                    exec_net->do_preprocessing  = true;
                    exec_net->thresh            = prep_json.value("thresh",          0);
                    exec_net->offsetLow         = prep_json.value("offsetLow",       0);
                    exec_net->offsetHigh        = prep_json.value("offsetHigh",      0);
                    exec_net->isHollow          = prep_json.value("isHollow",        false);
                    exec_net->thresh_type       = prep_json.value("thresh_type",     "");
                    exec_net->fithull           = prep_json.value("fitHull",         false);
                    exec_net->contIdx           = prep_json.value("contIdx",         0);
                    exec_net->withBackground    = prep_json.value("withBackground",  false);
                } else {
                    exec_net->do_preprocessing = false;
                }
            } catch (const std::exception &e) {
                std::cerr << "Failed to parse preprocessing.json: " << e.what() << endl;
            }
        } else {
            exec_net->do_preprocessing = false;
        }
    } else {
        exec_net->do_preprocessing = false;
    }

    /*
     * Load the model into both engines, time each, keep the faster.
     *
     * Anomaly detection had no choice to make: it was ONNX Runtime or
     * nothing, and the session was built in the model struct's constructor.
     * Now OpenCV dnn gets a turn, and the quicker of the two on THIS board
     * with THIS file runs the inspection. See BackendRace.h -- the two have
     * to agree on the anomaly map before speed is allowed to pick between
     * them, because the map is what the verdict is read from.
     */
    {
        using dl_backend::Backend;

        exec_net->net = cv::dnn::Net();
        exec_net->ort_session.reset();
        exec_net->ov.reset();
        exec_net->backend = Backend::None;
        exec_net->dnn_ms = exec_net->ort_ms = exec_net->ov_ms = -1.0;
        exec_net->engine_note.clear();
        exec_net->output_names.clear();
        exec_net->score_out = exec_net->map_out = -1;

        /*
         * THE MODEL BYTES, de-obfuscated, read once for every engine.
         *
         * Each engine used to open `onnx_path` itself. An uploaded model
         * carries +195 on every byte -- the first is 0xcb where a ModelProto's
         * is 0x08 -- so none of them could parse it: the race ended in
         * Backend::None and every part failed as "not inspected". Only a plain
         * file placed on disk by hand ever loaded. Segmentation already read
         * its model this way; this is that code, now in one place.
         *
         * A buffer that already starts 0x08 is passed through untouched, so a
         * plain file keeps working.
         */
        std::vector<unsigned char> model_bytes;
        std::string read_error;
        {
            std::ifstream fin(onnx_path, std::ios::binary);
            if (!fin.is_open()) {
                read_error = "cannot open " + onnx_path;
            } else {
                model_bytes.assign(std::istreambuf_iterator<char>(fin),
                                   std::istreambuf_iterator<char>());
                if (model_bytes.empty())
                    read_error = "the model file is empty";
                else if (model_bytes[0] != 0x08)
                    for (auto& b : model_bytes)
                        b = static_cast<unsigned char>(b - 195);
            }
        }
        const std::string model_string(
            reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());

        // ── Candidate 1: ONNX Runtime ────────────────────────────────────
        dl_backend::Candidate ort;
        ort.backend = Backend::Ort;
        try {
            /*
             * CUDA where this ONNX Runtime has it (the Jetson; see
             * vision/dl/OrtDevice.h), else GLOBAL_OPTS (the Pi). CUDA is
             * added per load rather than in initialize_global_ort(), which
             * runs from a static constructor. A GPU that cannot take the
             * model falls back to the CPU settings.
             *
             * TensorRT waits for this feature to be ported to per-feature
             * models: its engine is built in the background and swapped in,
             * as segmentation does.
             */
            if (ort_device::available(ort_device::Provider::Cuda)) {
                try {
                    Ort::SessionOptions gpu = GLOBAL_OPTS.Clone();
                    ort_device::appendCuda(gpu);
                    exec_net->ort_session = std::make_unique<Ort::Session>(
                        GLOBAL_ENV, model_bytes.data(), model_bytes.size(), gpu);
                    // The global holder is destroyed after CUDA at exit.
                    static std::once_flag once;
                    std::call_once(once, [] {
                        ort_device::atExit([] { (void)dl_anomaly_model_1.release(); });
                    });
                    cout << "Anomaly model on the GPU (CUDA): " << onnx_path << endl;
                } catch (const Ort::Exception& e) {
                    cerr << "Anomaly model could not load on the GPU, using the "
                            "CPU: " << e.what() << endl;
                }
            }
            if (!read_error.empty())
                throw std::runtime_error(read_error);
            if (!exec_net->ort_session)
                exec_net->ort_session = std::make_unique<Ort::Session>(
                    GLOBAL_ENV, model_bytes.data(), model_bytes.size(), GLOBAL_OPTS);
            ort.loaded = true;
        } catch (const std::exception& e) {
            exec_net->ort_session.reset();
            ort.loadError = e.what();
        }

        /*
         * Which output is the anomaly map, and which is the score.
         *
         * Both were assumed: anomalib's names in a fixed order, and the map
         * always third. By NAME first, since that is exact when the model is
         * anomalib's, then by shape -- the map is the output with the most
         * values, the score the one with a single float. `pred_label` also
         * holds one value, which is why the type has to be looked at and not
         * just the count.
         */
        std::vector<std::vector<int64_t>> out_shapes;
        if (ort.loaded) {
            try {
                Ort::AllocatorWithDefaultOptions alloc;
                exec_net->input_name =
                    exec_net->ort_session->GetInputNameAllocated(0, alloc).get();

                const auto in_shape = exec_net->ort_session->GetInputTypeInfo(0)
                                          .GetTensorTypeAndShapeInfo().GetShape();
                if (in_shape.size() == 4) {
                    if (in_shape[1] == 1 || in_shape[1] == 3)
                        exec_net->channels = int(in_shape[1]);
                    if (in_shape[2] > 0 && in_shape[3] > 0) {
                        if (in_shape[2] != in_shape[3])
                            cout << "Model wants a " << in_shape[3] << "x" << in_shape[2]
                                 << " input; this feature feeds a square one, so using "
                                 << in_shape[2] << endl;
                        exec_net->img_size = int(in_shape[2]);
                    }
                }

                const size_t n_out = exec_net->ort_session->GetOutputCount();
                size_t best_map = 0, best_count = 0;
                int first_float_scalar = -1;
                for (size_t i = 0; i < n_out; ++i) {
                    exec_net->output_names.push_back(
                        exec_net->ort_session->GetOutputNameAllocated(i, alloc).get());
                    /*
                     * The TypeInfo is held in a named variable on purpose.
                     * GetTensorTypeAndShapeInfo() hands back an UNOWNED view
                     * into it, so calling it on the temporary that
                     * GetOutputTypeInfo() returns leaves a dangling view the
                     * moment the full expression ends -- and reading a rank
                     * out of that asks for a vector of garbage length.
                     */
                    const Ort::TypeInfo type_info =
                        exec_net->ort_session->GetOutputTypeInfo(i);
                    const auto info = type_info.GetTensorTypeAndShapeInfo();
                    out_shapes.push_back(info.GetShape());
                    const size_t count = info.GetElementCount();
                    if (count > best_count) { best_count = count; best_map = i; }
                    if (count == 1 && first_float_scalar < 0 &&
                        info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                        first_float_scalar = int(i);

                    const std::string& nm = exec_net->output_names.back();
                    if (nm == "anomaly_map")     exec_net->map_out   = int(i);
                    else if (nm == "pred_score") exec_net->score_out = int(i);
                }
                if (exec_net->map_out   < 0) exec_net->map_out   = int(best_map);
                if (exec_net->score_out < 0) exec_net->score_out = first_float_scalar;

                cout << "Model tensors: in=" << exec_net->input_name
                     << " size=" << exec_net->img_size
                     << " channels=" << exec_net->channels
                     << " outputs=" << n_out
                     << " map=" << (exec_net->map_out >= 0
                                        ? exec_net->output_names[exec_net->map_out]
                                        : std::string("?"))
                     << " score=" << (exec_net->score_out >= 0
                                        ? exec_net->output_names[exec_net->score_out]
                                        : std::string("none"))
                     << endl;
            } catch (const std::exception& e) {
                cerr << "Could not read the model's tensors: " << e.what() << endl;
            }
        }

        // ── Candidate 2: OpenCV dnn ──────────────────────────────────────
        dl_backend::Candidate dnn;
        dnn.backend = Backend::Dnn;
        try {
            if (!read_error.empty())
                throw std::runtime_error(read_error);
            // The buffer overload, for the same reason ORT takes one: the file
            // on disk is obfuscated and this is the plain graph.
            // VisionInspectionWizard: opened in a child first -- OpenCV's importer can
            // crash on a graph it cannot handle (see DnnGuard.h).
            exec_net->net = dl_dnn_guard::readNetFromONNXGuarded(
                reinterpret_cast<const char*>(model_bytes.data()),
                model_bytes.size());
            if (exec_net->net.empty())
                throw std::runtime_error("readNetFromONNX returned an empty network");
            if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
                exec_net->net.setPreferableBackend(dnn::DNN_BACKEND_CUDA);
                exec_net->net.setPreferableTarget(dnn::DNN_TARGET_CUDA);
            }
            /*
             * With no session to ask, OpenCV names its own outputs. Their
             * order is not the model's, so the map is found by size after the
             * first forward below.
             */
            if (exec_net->output_names.empty()) {
                for (const auto& nm : exec_net->net.getUnconnectedOutLayersNames())
                    exec_net->output_names.push_back(nm);
                cout << "Output names from OpenCV dnn: " << exec_net->output_names.size()
                     << endl;
            }
            dnn.loaded = true;
        } catch (const std::exception& e) {
            exec_net->net = cv::dnn::Net();
            dnn.loadError = e.what();
        }

        if (exec_net->output_names.empty()) {
            // Neither engine could even name the outputs: nothing to run.
            cerr << "Anomaly model exposes no outputs" << endl;
            if (ort.loadError.empty()) ort.loadError = "no outputs";
            if (dnn.loadError.empty()) dnn.loadError = "no outputs";
            ort.loaded = dnn.loaded = false;
            exec_net->ort_session.reset();
            exec_net->net = cv::dnn::Net();
        }

        // ── Candidate 3: OpenVINO ────────────────────────────────────────
        /*
         * Absent in a build without the runtime, which is not an error: the
         * candidate stays unloaded with a reason and the other two race on.
         */
        dl_backend::Candidate ovc;
        if (dl_openvino::builtIn()) {
            ovc.backend = Backend::OpenVino;
            if (!read_error.empty()) {
                ovc.loadError = read_error;
            } else {
                std::string ov_error;
                exec_net->ov = dl_openvino::load(model_string, 3, ov_error);
                if (exec_net->ov)
                    ovc.loaded = true;
                else
                    ovc.loadError = ov_error;
            }
        }

        // ── The same input to every engine ───────────────────────────────
        const int im = exec_net->img_size;
        const cv::Mat blob = dnn::blobFromImage(
            dl_backend::probeImage(im, exec_net->channels),
            1.0 / 255.0, cv::Size(im, im), cv::Scalar(), false, false);

        std::vector<int64_t> input_shape = {1, exec_net->channels, im, im};
        std::vector<const char*> in_names { exec_net->input_name.c_str() };
        std::vector<const char*> out_names;
        for (const auto& nm : exec_net->output_names) out_names.push_back(nm.c_str());

        int ort_h = 0, ort_w = 0, dnn_h = 0, dnn_w = 0, ov_h = 0, ov_w = 0;

        /*
         * The anomaly map's real height and width, taken from the tensor that
         * came back rather than assumed. The map was wrapped as a 256x256
         * cv::Mat whatever the model's size was, so a 224x224 model read
         * 60 kB past the end of its own output on every frame.
         */
        const auto mapDims = [](const std::vector<int64_t>& shape, size_t count,
                                int& h, int& w) {
            h = w = 0;
            for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
                if (*it <= 1) continue;
                if (w == 0)      w = int(*it);
                else if (h == 0) { h = int(*it); break; }
            }
            if (h == 0 && w > 0) h = 1;                       // a 1-D map
            if (h <= 0 || w <= 0 || size_t(h) * size_t(w) != count) {
                // Dynamic axes, or a shape that does not match what arrived.
                h = 0; w = 0;
            }
        };

        if (ort.loaded && exec_net->map_out >= 0) {
            ort.ms = dl_backend::medianMs([&] {
                Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(
                    OrtArenaAllocator, OrtMemTypeDefault);
                Ort::Value in = Ort::Value::CreateTensor<float>(
                    mem, (float*)blob.data, blob.total(),
                    input_shape.data(), input_shape.size());
                auto outs = exec_net->ort_session->Run(
                    Ort::RunOptions{nullptr},
                    in_names.data(), &in, 1,
                    out_names.data(), out_names.size());

                const auto info = outs[exec_net->map_out].GetTensorTypeAndShapeInfo();
                const size_t n = info.GetElementCount();
                mapDims(info.GetShape(), n, ort_h, ort_w);
                const float* d = outs[exec_net->map_out].GetTensorMutableData<float>();
                ort.probe.assign(d, d + n);
            }, 5, 1, 1500.0, &ort.runError);
        } else if (ort.loaded) {
            ort.loaded = false;
            ort.loadError = "the anomaly map output could not be identified";
        }

        if (dnn.loaded) {
            std::vector<cv::String> dnn_out_names(exec_net->output_names.begin(),
                                                  exec_net->output_names.end());
            dnn.ms = dl_backend::medianMs([&] {
                std::vector<cv::Mat> outs;
                exec_net->net.setInput(blob);
                exec_net->net.forward(outs, dnn_out_names);

                /*
                 * Which of these is the map. When ONNX Runtime named the
                 * outputs, the index it chose applies; otherwise OpenCV's own
                 * order is unknown, so the biggest output is the map.
                 */
                int idx = exec_net->map_out;
                if (idx < 0 || idx >= int(outs.size())) {
                    idx = 0;
                    for (int i = 1; i < int(outs.size()); ++i)
                        if (outs[i].total() > outs[idx].total()) idx = i;
                }
                const cv::Mat& out = outs[idx];
                const cv::Mat src = out.isContinuous() ? out : out.clone();
                cv::Mat flat;
                src.reshape(1, 1).convertTo(flat, CV_32F);

                std::vector<int64_t> shape;
                for (int d = 0; d < out.dims; ++d) shape.push_back(out.size[d]);
                mapDims(shape, flat.total(), dnn_h, dnn_w);

                dnn.probe.assign(flat.ptr<float>(), flat.ptr<float>() + flat.total());
            }, 5, 1, 1500.0, &dnn.runError);
        }

        if (ovc.loaded) {
            ovc.ms = dl_backend::medianMs([&] {
                const dl_openvino::Result r = dl_openvino::infer(
                    *exec_net->ov, (const float*)blob.data, input_shape);
                if (!r.ok)
                    throw std::runtime_error(r.error);
                /*
                 * Which output is the map. OpenVINO keeps the graph's own
                 * order, so the index ONNX Runtime settled on applies; with
                 * no such index the biggest output is the map, exactly as the
                 * OpenCV dnn branch decides it.
                 */
                int idx = exec_net->map_out;
                if (idx < 0 || idx >= int(r.outputs.size())) {
                    idx = 0;
                    for (int i = 1; i < int(r.outputs.size()); ++i)
                        if (r.outputs[i].count > r.outputs[idx].count) idx = i;
                }
                const dl_openvino::Tensor& o = r.outputs[idx];
                mapDims(o.shape, o.count, ov_h, ov_w);
                ovc.probe.assign(o.data, o.data + o.count);
            }, 5, 1, 1500.0, &ovc.runError);
        }

        // ── The verdict ──────────────────────────────────────────────────
        /*
         * An explicit choice in the recipe wins outright, PROVIDED that engine
         * loaded and ran, and provided its map matches ONNX Runtime's. The map
         * is what the verdict is read from, so choosing an engine stays a
         * performance decision and never becomes a correctness one.
         */
        dl_backend::Choice choice = dl_backend::decide(dnn, ort, ovc);
        const dl_backend::Candidate* asked =
            wanted == Backend::Dnn      ? &dnn
          : wanted == Backend::Ort      ? &ort
          : wanted == Backend::OpenVino ? &ovc
                                        : nullptr;
        if (asked) {
            if (asked->loaded && asked->ms >= 0.0) {
                float diff = 0.0f;
                const bool agrees =
                    wanted == Backend::Ort ||
                    !(ort.loaded && ort.ms >= 0.0) ||
                    dl_backend::outputsAgree(asked->probe, ort.probe,
                                             dl_backend::kAgreeTolerance, &diff);
                if (agrees) {
                    choice.backend = wanted;
                    choice.reason = std::string(dl_backend::name(wanted))
                                  + ", chosen for this feature";
                } else {
                    char buf[200];
                    std::snprintf(buf, sizeof buf,
                                  "%s was chosen for this feature but its anomaly "
                                  "map differs from ONNX Runtime's by %.3f, over "
                                  "the %.3f allowed - running ONNX Runtime instead",
                                  dl_backend::name(wanted), double(diff),
                                  double(dl_backend::kAgreeTolerance));
                    choice.backend = Backend::Ort;
                    choice.agreed = false;
                    choice.reason = buf;
                }
            } else {
                choice.reason = std::string(dl_backend::name(wanted))
                              + " was chosen for this feature but could not run"
                                " it (" + (asked->loaded
                                    ? (asked->runError.empty() ? std::string("would not run")
                                                               : asked->runError)
                                    : asked->loadError)
                              + ") - " + choice.reason;
            }
        }

        exec_net->backend     = choice.backend;
        exec_net->dnn_ms      = choice.dnnMs;
        exec_net->ort_ms      = choice.ortMs;
        exec_net->ov_ms       = choice.ovMs;
        exec_net->engine_note = choice.reason;

        if (choice.backend == Backend::Dnn) {
            exec_net->map_h = dnn_h; exec_net->map_w = dnn_w;
        } else if (choice.backend == Backend::OpenVino) {
            exec_net->map_h = ov_h; exec_net->map_w = ov_w;
        } else {
            exec_net->map_h = ort_h; exec_net->map_w = ort_w;
        }

        // Release the losers: a model costs one engine, not three.
        if (choice.backend != Backend::Ort) exec_net->ort_session.reset();
        if (choice.backend != Backend::Dnn) exec_net->net = cv::dnn::Net();
        if (choice.backend != Backend::OpenVino) exec_net->ov.reset();

        if (choice.backend == Backend::None) {
            cerr << "Anomaly model NOT LOADED: " << choice.reason << endl;
        } else if (exec_net->map_h <= 0 || exec_net->map_w <= 0) {
            /*
             * An engine ran but the map's shape could not be pinned down. The
             * old code would have carried on and wrapped it as 256x256; there
             * is no safe guess, so the model does not load and the feature
             * fails the part rather than reading past a buffer.
             */
            cerr << "Anomaly model NOT LOADED: the anomaly map's shape could not "
                    "be determined from the model" << endl;
            exec_net->backend = Backend::None;
            exec_net->ort_session.reset();
            exec_net->net = cv::dnn::Net();
            exec_net->ov.reset();
            exec_net->engine_note = "the anomaly map's shape could not be determined";
        } else {
            cout << "Anomaly engine: " << dl_backend::name(choice.backend)
                 << " -- " << choice.reason
                 << " | map " << exec_net->map_w << "x" << exec_net->map_h
                 << " | img_size=" << exec_net->img_size << endl;
            if (!choice.agreed)
                cerr << "WARNING: the engines do not agree on this model's "
                        "anomaly map, so the ones that differ from ONNX Runtime "
                        "are not trusted with it whatever their speed. The "
                        "reason above names them." << endl;
        }
    }
}
//int8 model changes on rpi end


//int8 model changes on rpi start
//void load_anomaly_model_from_path(const QString &ftr_type, String model_path)
//{
//    if (ftr_type.contains("dl_anomaly_model_1"))
//    {
//        dl_anomaly_model_1 = std::make_unique<AnomalyModel>(
//            GLOBAL_ENV, GLOBAL_OPTS, model_path
//        );

//        load_anomaly_model_in_memory(model_path, 8001,dl_anomaly_model_1,false);
//    }
//    else
//        qWarning() << "Unknown feature type:" << ftr_type;
//}

void load_anomaly_model_from_path(const QString &ftr_type, String model_path)
{
    if (ftr_type.contains("dl_anomaly_model_1"))
    {
        // Initialize ORT options first
        initialize_global_ort();

        dl_anomaly_model_1 = std::make_unique<AnomalyModel>();
        load_anomaly_model_in_memory(model_path, 8001, dl_anomaly_model_1, false);
    }
    else
        qWarning() << "Unknown feature type:" << ftr_type;
}
//int8 model changes on rpi end

//int8 model changes on rpi start
//int pred_on_anomaly(Mat img, std::unique_ptr<AnomalyModel> &net, double conf_threshold, Mat &mask_out, Mat &conf_msk, const Rect &boundingBox, Mat &bimg2, Mat &bimg3, bool display, bool do_preprocessing, int port, bool USE_API = true){

//    Size org_img_size = img.size();
//    Mat dl_inp = img.clone();

//    if (dl_inp.channels() == 1) {
//        cvtColor(dl_inp, dl_inp, COLOR_GRAY2BGR);
//    }
//    int ims = net->img_size;
//    cv::resize(dl_inp, dl_inp, cv::Size(ims, ims));
//    dl_inp.convertTo(dl_inp, CV_32F, 1.0 / 255.0);

//    // CHW blob
//    cv::Mat blob;
//    cv::dnn::blobFromImage(dl_inp, blob);

//    std::vector<int64_t> input_shape = {1, 3, ims, ims};

//    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
//                OrtAllocatorType::OrtArenaAllocator,
//                OrtMemType::OrtMemTypeDefault
//                );

//    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
//                mem_info,
//                (float*)blob.data,
//                blob.total(),
//                input_shape.data(),
//                input_shape.size()
//                );

//    const char* input_names[]  = {"inpt.1"};
//    const char* output_names[] = {"anomaly_map"};


//    Ort::Value output_tensor(nullptr);

//    auto start = std::chrono::high_resolution_clock::now();
//    std::lock_guard<std::mutex> lock(net->mtx); // lock the mutex

//    auto outputs = net->session.Run(
//                Ort::RunOptions{nullptr},
//                input_names, &input_tensor, 1,
//                output_names, 1
//                );
//    auto stop = std::chrono::high_resolution_clock::now();
//    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
//    std::cout << "execution time DL forward (ORT): " << duration.count() << "\n";

//    float* out = outputs[0].GetTensorMutableData<float>();
//    // constant output size
//    cv::Mat msk(224, 224, CV_32F, out);
//    if(display)
//        display_img("model msk", msk, cv::Size(600,600));
//    print_min_max("model mask : ",msk);
//    conf_msk = (msk * 100.0f);
//    print_min_max("100 mask : ",conf_msk);

//    cv::Size imgSize = img.size();
//    cv::resize(conf_msk, conf_msk, imgSize, 0, 0, cv::INTER_NEAREST);

//    cv::resize(msk, msk, imgSize, 0, 0, cv::INTER_NEAREST);

//    cv::threshold(conf_msk, msk, 95, 255, cv::THRESH_BINARY);
//    if(display)
//        display_img("Thresh msk", msk, cv::Size(600,600));
//    print_min_max("Thresh msk : ",msk);
//    conf_msk.convertTo(conf_msk, CV_8UC1);
//    msk.convertTo(msk, CV_8UC1);

//    //        display_img("msk", msk, cv::Size(600,600));

//    if (do_preprocessing)
//    {
//        msk.copyTo(bimg2(boundingBox));
//        mask_out = bimg2.clone();
//        conf_msk.copyTo(bimg3(boundingBox));
//        conf_msk = bimg3.clone();
//    }
//    else {
//        msk.copyTo(mask_out);
//    }
//    return 1;

//}

int pred_on_anomaly(Mat img, std::unique_ptr<AnomalyModel> &net, double conf_threshold,
                    Mat &mask_out, Mat &conf_msk,
                    const Rect &boundingBox, Mat &bimg2, Mat &bimg3,
                    bool display, bool do_preprocessing,
                    int port, bool USE_API = true)
{


    Mat dl_inp = img.clone();
    if (dl_inp.channels() == 1)
        cvtColor(dl_inp, dl_inp, COLOR_GRAY2BGR);

    int ims = net->img_size;
    cv::resize(dl_inp, dl_inp, cv::Size(ims, ims));
    dl_inp.convertTo(dl_inp, CV_32F, 1.0 / 255.0);

    cv::Mat blob;
    cv::dnn::blobFromImage(dl_inp, blob);

    /*
     * The anomaly map, from whichever engine won the race at load time.
     *
     * `msk` owns a copy rather than pointing into the engine's output: the
     * ONNX Runtime tensors are freed at the end of this block, and the
     * previous code kept a cv::Mat header over one of them -- and sized that
     * header 256x256 whatever the model's real output was.
     */
    cv::Mat msk;
    float pred_score = std::numeric_limits<float>::quiet_NaN();

    const auto t_start = std::chrono::high_resolution_clock::now();

    if (net->backend == dl_backend::Backend::OpenVino && net->ov) {
        const std::vector<int64_t> input_shape = {1, net->channels, ims, ims};
        dl_openvino::Result result;
        {
            std::lock_guard<std::mutex> lock(net->mtx);
            result = dl_openvino::infer(*net->ov, (const float*)blob.data,
                                        input_shape);
        }
        if (!result.ok) {
            cerr << "OpenVINO gave no anomaly map: " << result.error << endl;
            return -1;
        }
        /*
         * Which output is the map, by the rule the other two branches use: the
         * index settled on at load, else the biggest output.
         */
        int idx = net->map_out;
        if (idx < 0 || idx >= int(result.outputs.size())) {
            idx = 0;
            for (int i = 1; i < int(result.outputs.size()); ++i)
                if (result.outputs[i].count > result.outputs[idx].count) idx = i;
        }
        if (result.outputs.empty()) {
            cerr << "Anomaly model gave no map output" << endl;
            return -1;
        }
        const size_t want = size_t(net->map_h) * size_t(net->map_w);
        if (result.outputs[idx].count != want) {
            // A different size than the load settled on. Refusing is the only
            // safe answer; reading the shorter buffer would read past its end.
            cerr << "Anomaly map is " << result.outputs[idx].count
                 << " values, expected " << want << endl;
            return -1;
        }
        cv::Mat(net->map_h, net->map_w, CV_32F,
                const_cast<float*>(result.outputs[idx].data)).copyTo(msk);

        if (net->score_out >= 0 && net->score_out < int(result.outputs.size()) &&
            result.outputs[net->score_out].count > 0)
            pred_score = result.outputs[net->score_out].data[0];
    }
    else if (net->backend == dl_backend::Backend::Ort && net->ort_session) {
        std::vector<int64_t> input_shape = {1, net->channels, ims, ims};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, (float*)blob.data, blob.total(),
            input_shape.data(), input_shape.size());

        // The model's own names, read off the graph at load. These were
        // anomalib's, hardcoded, so any other exporter's model failed here.
        std::vector<const char*> input_names { net->input_name.c_str() };
        std::vector<const char*> output_names;
        for (const auto& nm : net->output_names) output_names.push_back(nm.c_str());

        std::vector<Ort::Value> outputs;
        {
            std::lock_guard<std::mutex> lock(net->mtx);
            outputs = net->ort_session->Run(
                Ort::RunOptions{nullptr},
                input_names.data(), &input_tensor, 1,
                output_names.data(), output_names.size());
        }

        if (net->map_out < 0 || net->map_out >= int(outputs.size())) {
            cerr << "Anomaly model gave no map output" << endl;
            return -1;
        }
        const size_t want = size_t(net->map_h) * size_t(net->map_w);
        const size_t got =
            outputs[net->map_out].GetTensorTypeAndShapeInfo().GetElementCount();
        if (got != want) {
            // A different size than the load settled on. The old code read
            // 256x256 regardless; refusing is the only safe answer.
            cerr << "Anomaly map is " << got << " values, expected " << want << endl;
            return -1;
        }
        cv::Mat(net->map_h, net->map_w, CV_32F,
                outputs[net->map_out].GetTensorMutableData<float>()).copyTo(msk);

        if (net->score_out >= 0 && net->score_out < int(outputs.size()))
            pred_score = outputs[net->score_out].GetTensorMutableData<float>()[0];
    }
    else {
        std::vector<cv::String> output_names(net->output_names.begin(),
                                             net->output_names.end());
        std::vector<cv::Mat> outputs;
        {
            std::lock_guard<std::mutex> lock(net->mtx);
            net->net.setInput(blob);
            net->net.forward(outputs, output_names);
        }

        int idx = net->map_out;
        if (idx < 0 || idx >= int(outputs.size())) {
            idx = 0;
            for (int i = 1; i < int(outputs.size()); ++i)
                if (outputs[i].total() > outputs[idx].total()) idx = i;
        }
        const size_t want = size_t(net->map_h) * size_t(net->map_w);
        if (outputs.empty() || outputs[idx].total() != want) {
            cerr << "Anomaly map is " << (outputs.empty() ? 0 : outputs[idx].total())
                 << " values, expected " << want << endl;
            return -1;
        }
        const cv::Mat& out = outputs[idx];
        const cv::Mat src = out.isContinuous() ? out : out.clone();
        src.reshape(1, net->map_h).convertTo(msk, CV_32F);

        if (net->score_out >= 0 && net->score_out < int(outputs.size()) &&
            outputs[net->score_out].total() >= 1)
            pred_score = outputs[net->score_out].reshape(1, 1).at<float>(0);
    }

    const auto t_end = std::chrono::high_resolution_clock::now();
    cout << dl_backend::name(net->backend) << " forward: "
         << std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count()
         << " milliseconds" << endl;
    cout << "Pred score: " << pred_score << endl;
    if (display)
        display_img("model msk", msk, cv::Size(600, 600));

    print_min_max("model mask : ", msk);

    conf_msk = msk * 100.0f;
    print_min_max("100 mask : ", conf_msk);

    cv::Size imgSize = img.size();
    cv::resize(conf_msk, conf_msk, imgSize, 0, 0, cv::INTER_NEAREST);
    cv::resize(msk,      msk,      imgSize, 0, 0, cv::INTER_NEAREST);

    cv::threshold(conf_msk, msk, 95, 255, cv::THRESH_BINARY); //95 ->conf_threshold
    if (display)
        display_img("Thresh msk", msk, cv::Size(600, 600));

    print_min_max("Thresh msk : ", msk);
    conf_msk.convertTo(conf_msk, CV_8UC1);
    msk.convertTo(msk, CV_8UC1);

    if (do_preprocessing) {
        msk.copyTo(bimg2(boundingBox));
        mask_out = bimg2.clone();
        conf_msk.copyTo(bimg3(boundingBox));
        conf_msk = bimg3.clone();
    } else {
        msk.copyTo(mask_out);
    }

    return 1;
}
//int8 model changes on rpi end


double do_postprocessing_segmentation(Mat &mask_dl_out,Mat &conf_msk ,Mat &OverlayImage, Rect rt, int min_area,int conf_threshold,bool display ){

    double output_val = 0;
    try{
    double fontScale = double(OverlayImage.cols) / 1024;
    int fontthickness = double(OverlayImage.cols) / 409;
    int lt =2 ;
    vector<vector<Point>> contours;
    findContours(mask_dl_out, contours, RETR_CCOMP, CHAIN_APPROX_NONE);

    double max_area_less_than_min_area = -1;
    double min_area_greater_than_min_area = 1000000;
    vector<vector<Point>> defect_contours;
    Mat labels, stats, centroids;

    for(int i = 0; i < contours.size(); i++) {
        double area_tmp = contourArea(contours[i]);

        // Fit a minimum area rotated rectangle
        RotatedRect rrect = minAreaRect(contours[i]);
        float w = rrect.size.width;
        float h = rrect.size.height;

        // Handle possible rotation cases
        if (w == 0 || h == 0)
            continue;
        cout << "Founded Ratio (w/h): " << w / h << "  (or)  (h/w): " << h / w << endl;

        // If height is > X the width, directly push to defect_contours and skip rest
        if (h > 8 * w) {
            cout << "Suited Ratios (w/h): " << w / h << "  (or)  (h/w): " << h / w << endl;

            defect_contours.push_back(contours[i]);
            continue;
        }

        // Normal area-based processing
        if (area_tmp < min_area) {
            if (area_tmp > max_area_less_than_min_area) {
                max_area_less_than_min_area = area_tmp;
            }
            continue;
        }

        if (area_tmp < min_area_greater_than_min_area) {
            min_area_greater_than_min_area = area_tmp;
        }

        defect_contours.push_back(contours[i]);
    }

    if(min_area_greater_than_min_area>999999){
        min_area_greater_than_min_area = -1;
    }


    // Process contours and remove those whose mean is less than 85
    vector<vector<Point>> valid_defect_contours;  // New container to store valid contours

    for (int i = 0; i < defect_contours.size(); i++) {
        Mat msk_tmp = Mat(mask_dl_out.size(), CV_8U, Scalar(0));
        drawContours(msk_tmp, defect_contours, i, Scalar(255), -1);

        // Check if there are zero pixels inside the contour
        int total_pixels = countNonZero(msk_tmp);
        int nonzero_pixels = countNonZero(conf_msk & msk_tmp);  // Count nonzero pixels in the mask
        cout << "total_pixels " << total_pixels << "nonzero_pixels " << nonzero_pixels << endl;
        // If zero pixels exist inside, add the contour directly
        if (nonzero_pixels + 1000 < total_pixels) {
            valid_defect_contours.push_back(defect_contours[i]);
            continue;  // Skip the conf_th check
        }


        // Calculate the mean and standard deviation of the contour in the mask
        Scalar mean1, std1;
        meanStdDev(conf_msk, mean1, std1, msk_tmp);
        cout << "def conf : conf_th" << mean1[0] << ":"<< conf_threshold << endl;
        Moments M = moments(msk_tmp, true);
        Point centroid(int(M.m10 / M.m00), int(M.m01 / M.m00));

        if (mean1[0] >= conf_threshold) {

            putText(OverlayImage, "C" + to_string(int(mean1[0])),
                    centroid + Point(rt.x, rt.y), FONT_HERSHEY_DUPLEX, fontScale, Scalar(0, 255, 0), fontthickness);


            valid_defect_contours.push_back(defect_contours[i]);
        }
    }

    // Replace defect_contours with valid ones
    cout <<"valid_defect_contours size" << valid_defect_contours.size() << endl;
    defect_contours = valid_defect_contours;

    drawContours(OverlayImage, defect_contours, -1, Scalar(0,0,255), lt, LINE_8, noArray(), INT_MAX, Point(rt.x, rt.y));


    putText(OverlayImage, "DL areas : " + to_string(int(max_area_less_than_min_area))+" : "+to_string(int(min_area_greater_than_min_area)),
            Point(100, 200), FONT_HERSHEY_DUPLEX, fontScale, Scalar(0,255,0), fontthickness);

    if(display)
        display_img("min area : mask_dl_out", OverlayImage,Size(600,600));
    /*
     * VisionInspectionWizard: the NUMBER of anomalous regions kept, which is
     * what the caller judges (judge_nok_count) and what the Detection panel
     * promises ("the feature's value is the NUMBER of NOK regions").
     *
     * vizbot still returns the donor's flag here -- 0 when regions were found,
     * 1 when there were none -- so there a part WITH anomalies counts 0 and
     * passes Min 0 / Max 0, and a clean part counts 1 and fails. And an
     * exception returned 0, i.e. "no anomalies". Both fixed in this copy only;
     * an exception now reports -1, which the caller fails as not inspected.
     */
    output_val = double(defect_contours.size());
    cout << "anomalous regions " << output_val << endl;

} catch (const cv::Exception& e) {
    std::cerr << "OpenCV exception caught!" << std::endl;
    std::cerr << "Error message: " << e.what() << std::endl;
    output_val = -1;
}catch (const std::exception& e) {
    std::cerr << "⚠️ Exception caught!" << std::endl;
    std::cerr << "Error message: " << e.what() << std::endl;
    output_val = -1;
}  catch (...) {
    std::cerr << "Unknown exception caught!" << std::endl;
    output_val = -1;
}
    return output_val;
}

bool is_ort_model_loadedAfterAddingtoOSM(std::unique_ptr<AnomalyModel> &net, Mat &OverlayImage, features *ftri, bool &decision, bool is_calib){


     if (!net->ready()){
        cout << "Model Empty : Feature is there. " << endl;
        double fontScale = double(OverlayImage.cols) / 1024;
        int fontthickness = double(OverlayImage.cols) / 409;
        putText(OverlayImage, "Model : Not Loaded" ,  Point(100, 200), FONT_HERSHEY_DUPLEX, fontScale, Scalar(0,0,255), fontthickness);

        ftri->recycleDecision = true;
        double output_val = 0;
        set_ftri_mparams(output_val, ftri, decision, is_calib, OUTPUT_TRUE_FALSE);
        return false;
    }
    return true;
}

double dl_anomaly_model_1_caller(Mat _img, Rect rt, common_variables1_args &camera_info1, Mat &OverlayImage, features *ftri, bool &decision, bool is_calib, int frame_idx)
{

    dl_nvidia_anomaly_archive_struct *program_info1_ptr;
    get_current_program_info(program_info1_ptr, ftri, is_calib, frame_idx);
    cout << "ftri name : " << ftri->name.toStdString() << endl;
    // Step 2 : retrieve the structure you need to pass to the function

    std::unique_ptr<AnomalyModel> &net = dl_anomaly_model_1;


    /*
     * The model the operator uploaded for THIS feature.
     *
     * sParam[4] is where the upload command writes it (see
     * XmlProgramRepository::updateModel). The path that used to be here was
     * the donor's own and does not exist on this machine, so the feature ran
     * whatever happened to be loaded already -- or nothing at all.
     */
    const string onnx_path =
        ftri->sParam.size() > 4 ? ftri->sParam[4].trimmed().toStdString() : string();

    /*
     * WHICH ENGINE executes it: sParam[2] -- "dnn", "openvino", "ort", or
     * empty for no preference, which races them as this always did. Same slot
     * and same words as segmentation and classification, so one dropdown
     * serves all three.
     */
    const dl_backend::Backend wanted = dl_backend::requested(
        ftri->sParam.size() > 2 ? ftri->sParam[2].trimmed().toStdString()
                                : std::string());

    /*
     * Reload when this feature points at a different file, OR AT A DIFFERENT
     * ENGINE. The session is one global, so two anomaly features with
     * different models take turns loading -- seconds per frame. Correct, but
     * slow enough to notice: give each model its own feature, or share one
     * model between them.
     *
     * The engine belongs in this key because the engine is what was loaded:
     * keying on the path alone, choosing an engine changed the recipe and
     * nothing else -- the session already in memory kept running and the
     * journal kept naming the old engine.
     */
    static string loaded_path;
    static dl_backend::Backend loaded_engine = dl_backend::Backend::None;
    if (!onnx_path.empty() &&
        (dl_anomaly_model_1 == nullptr || !dl_anomaly_model_1->ready() ||
         loaded_path != onnx_path || loaded_engine != wanted)) {
        cout << "Loading anomaly model: " << onnx_path << endl;
        initialize_global_ort();
        dl_anomaly_model_1 = std::make_unique<AnomalyModel>();
        load_anomaly_model_in_memory(onnx_path, 8001, dl_anomaly_model_1, false,
                                     wanted);
        loaded_path = onnx_path;
        loaded_engine = wanted;
    }

    /*
     * No model means NOT INSPECTED, which is a FAIL.
     *
     * is_ort_model_loadedAfterAddingtoOSM carries the previous part's verdict
     * forward, so an unloaded model would pass every part behind one good
     * one. The Model panel's help promises the opposite, and a part nothing
     * looked at must never pass.
     */
    /*
     * `ready()`, not just a non-null pointer: the model object is now created
     * before the engines are tried, so it exists even when neither engine
     * could load the file. Testing the pointer alone would have walked into
     * inference with no engine behind it.
     */
    if (onnx_path.empty() || dl_anomaly_model_1 == nullptr ||
        !dl_anomaly_model_1->ready()) {
        const QString why = onnx_path.empty() ? QStringLiteral("No model uploaded")
                                              : QStringLiteral("Model : Not Loaded");
        ftri->result = why;
        if (!OverlayImage.empty())
            cv::putText(OverlayImage, why.toStdString(), cv::Point(25, 45),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        // Once: this failed the part and counted the defect, and then
        // set_ftri_mparams did both again -- two defects for one part.
        judge_not_inspected(ftri, decision);
        return -1;
    }

    int port = 8001;
    double fontScale = double(OverlayImage.cols) / 1024;
    int fontthickness = double(OverlayImage.cols) / 409;
    int lt = 2;

    int markerSize =   max(1.0, double(OverlayImage.cols)/120) ;
    int markerthickness = max(1.0, double(OverlayImage.cols)/300)  ;
    int text_line_spacing_y = max(1.0, double(OverlayImage.cols)/23)  ;

    cout << "Read Image" << _img.channels() << endl;

    double output_val = -1;
    string folderPath = "/home/qualviz/Desktop/QualViz/Saved_images/anomaly_detection";

    try{
        cout << "Read Image channels" << _img.channels() << endl;

        json body;
        int conf_threshold = ftri->cParam[0];
        int min_area = ftri->cParam[1];
        bool display = ftri->cParam[2];
        bool img_save = ftri->cParam[3];
        int threshold_val = ftri->cParam[4];
        int offset_low = ftri->cParam[5];
        int offset_high = 0;
        // Developer settings read from pp file
        bool do_preprocessing = net->do_preprocessing;
        string thresh_type = net->thresh_type;
        int contIdx = net->contIdx;
        bool isHollow = net->isHollow;
        bool fithull = net->fithull;
        bool withBackground = net->withBackground;

        Mat mask;
        Mat sel_roi_im = _img(rt).clone();
        Rect bbox;
        int centroid_based = true;
        print_size("sel_roi_im",sel_roi_im);
        Mat sqaure_dl_img;
        cout << "do_preprocessing : " << do_preprocessing << endl;
        if (do_preprocessing){
            if(!centroid_based){
                sqaure_dl_img = apply_preprocessing(sel_roi_im, mask,
                                                    threshold_val, // thresh
                                                    thresh_type,      // thresh_type
                                                    offset_high,             // offsetHigh
                                                    offset_low,   // offsetLow
                                                    contIdx,             // contIdx
                                                    isHollow,         // isHollow
                                                    fithull,          // fitHull
                                                    withBackground,// withBackground
                                                    bbox,
                                                    display);
            }
            else {
                if(sel_roi_im.channels() > 1){
                    cvtColor(sel_roi_im,sel_roi_im,COLOR_BGR2GRAY);
                }
                Mat thresh;
                threshold(sel_roi_im, thresh, threshold_val, 255, THRESH_BINARY);

                if(display)
                    display_img("thresh in centroid finder", thresh, Size(600,600));

                // --- Step 2: Find contours ---
                std::vector<std::vector<Point>> contours;
                std::vector<Vec4i> hierarchy;
                findContours(thresh, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

                if(!contours.empty()) {
                    // --- Step 3: Find the biggest contour by area ---
                    double maxArea = 0.0;
                    int maxIdx = -1;
                    for(size_t i = 0; i < contours.size(); i++) {
                        double area = contourArea(contours[i]);
                        if(area > maxArea) {
                            maxArea = area;
                            maxIdx = (int)i;
                        }
                    }
                    if(maxIdx != -1) {
                        // --- Step 4: Draw the biggest contour in green ---
                        drawContours(OverlayImage(rt), contours, maxIdx, Scalar(0,255,0), lt, LINE_AA);

                        // --- Step 5: Find centroid ---
                        Moments m = moments(contours[maxIdx]);
                        if(m.m00 != 0) {
                            Point centroid((int)(m.m10/m.m00), (int)(m.m01/m.m00));

                            // Mark centroid
                            circle(OverlayImage(rt), centroid, markerSize, Scalar(0,0,255), FILLED);

                            // --- Step 6: Draw a square around centroid ---
                            int half_size = 500;  // <-- you can set this manually
                            bbox = Rect(centroid.x - half_size, centroid.y - half_size, 2 * half_size, 2 * half_size);

                            // Ensure square is inside ROI
                            bbox &= Rect(0, 0, rt.width, rt.height);
                            rectangle(OverlayImage(rt), bbox, Scalar(255,0,0), 2);

                            sqaure_dl_img = sel_roi_im(bbox).clone();


                        }
                    }
                }


                // --- Step 7: Crop the square region ---


                if(display)
                    display_img("Inside : sqaure_dl_img", sqaure_dl_img, Size(600,600));
                // --- Step 8: Create folder if not exists & save image ---

            }
        }
        else {
            sqaure_dl_img = sel_roi_im.clone();
        }

        if(display)
            display_img("sqaure_dl_img",sqaure_dl_img);

        print_size("sqaure_dl_img",sqaure_dl_img);
        int img_size = dl_anomaly_model_1->img_size;
        cv::Mat mask_dl_out = cv::Mat(img_size, img_size, CV_32F, cv::Scalar(0));
        cv::Mat conf_msk = cv::Mat(img_size, img_size, CV_32F, cv::Scalar(0));

        print_size("sqaure_dl_img",sqaure_dl_img);
        // these are of size of masks irrepection of model
        Mat bimg2 = Mat::zeros(sel_roi_im.size(), CV_8UC1);
        Mat bimg3 = Mat::zeros(sel_roi_im.size(), CV_8UC1);
        int code_out;
        bool USE_API = false;

        code_out =  pred_on_anomaly(sqaure_dl_img, net, conf_threshold, mask_dl_out,conf_msk,  bbox,bimg2,bimg3, display,do_preprocessing, port,USE_API);

        cout << "predicted" << endl;
        if(code_out < 0){
            cout << "pred_anomaly cout < 0" << endl;
            return -1;
        }

        output_val = do_postprocessing_segmentation(mask_dl_out,conf_msk ,OverlayImage, rt, min_area,conf_threshold , display) ;

        /*
         * What the regions MEAN for this part.
         *
         * This model reports one mask, so its table holds a single class --
         * "Defect" unless the model named it. The operator decides what that
         * class does: NOK counts the regions and lets Min/Max judge them, OK
         * draws and labels them without failing the part, IGNORE takes them
         * out of the verdict entirely. A table naming a different model file
         * is out of date, so the model's own default stands instead.
         */
        model_classes::ClassTable table;
        const int slot = model_classes::tableSlot(ftri->tPick);
        const bool haveTable = slot >= 0 && slot < (int)ftri->tParam.size() &&
                               model_classes::fromJson(ftri->tParam[slot], &table) &&
                               table.model.toStdString() == onnx_path &&
                               !table.classes.empty();
        if (!haveTable)
            table = model_classes::defaultTable(QString::fromStdString(onnx_path));

        if (!table.classes.empty() && output_val > 0) {
            const model_classes::ClassInfo& only = table.classes.front();
            if (only.output != model_classes::Output::Nok) {
                const QString label =
                    only.name + (only.output == model_classes::Output::Ignore
                                     ? QStringLiteral(" (ignored)")
                                     : QStringLiteral(" (OK)"));
                ftri->result = label;
                if (!OverlayImage.empty())
                    cv::putText(OverlayImage, label.toStdString(), cv::Point(25, 45),
                                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 200, 0),
                                2, cv::LINE_AA);
                output_val = 0;          // found, drawn, but not counted against the part
            }
        }


    } catch (const cv::Exception& e) {
        std::cerr << "OpenCV exception caught!" << std::endl;
        std::cerr << "Error message: " << e.what() << std::endl;
        output_val = -1;
    }catch (const std::exception& e) {
        std::cerr << "⚠️ Exception caught!" << std::endl;
        std::cerr << "Error message: " << e.what() << std::endl;
        output_val = -1;
    }  catch (...) {
        std::cerr << "Unknown exception caught!" << std::endl;
        output_val = -1;
    }
    /*
     * output_val is the NOK REGION COUNT, or -1 when an exception meant
     * nothing judged this part. See judge_nok_count.
     */
    if (output_val < 0)
        judge_not_inspected(ftri, decision);
    else
        judge_nok_count(ftri, int(output_val), decision);
    return 1;

}


}
// VisionInspectionWizard: no static registration object -- nothing here reads
// vizbot's catalog; sv_deep_learning_tool.cpp calls the caller directly.
// static dl_nvidia_anomaly dl_nvidia_anomaly_dummy;
// below is the sample code to use this class in main.cpp; update this code according to your changes

/*



#------------------------ Sample 1. Measure MeasureDimension caller -----------------

#include "dl_nvidia_anomaly.h"
double Measure_caller(Mat _img, Rect rt, Mat& OverlayImage, string img_name){
Measure(_img, rt, OverlayImage, ns_dl_nvidia_anomaly::xmlSnippet);
return 1;
}

double MeasureDimension_caller(Mat _img, Rect rt, Mat& OverlayImage, string img_name){
MeasureDimension(_img, rt, OverlayImage, ns_dl_nvidia_anomaly::xmlSnippet);
return 1;
}


#------------------------ Sample 2. Individual fn caller -----------------

#include "dl_nvidia_anomaly.h"
int templatefn_caller(Mat _img, Rect rt, Mat& OverlayImage, string img_name){

ns_dl_nvidia_anomaly::dl_nvidia_anomaly_args info1;
ns_dl_nvidia_anomaly::templatefn(_img, rt, info1, OverlayImage);

cvtColor(_img, _img, COLOR_GRAY2BGR);
hconcat(_img, OverlayImage, OverlayImage);

return 1;

}
}


*/

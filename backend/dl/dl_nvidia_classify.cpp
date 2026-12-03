#include "DnnGuard.h"   // VisionInspectionWizard
#include "dl_nvidia_classify.h"
#include "OrtDevice.h"
#include "ModelClasses.h"
#include "QuantizeService.h"
#include <fstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <dirent.h>
#include <set>     // the classes already complained about
#include <algorithm> // std::max, for the Min/Max verdict
#include <utility> // for std::pair
#include <nlohmann/json.hpp>  // for JSON, or you can build manually
dl_nvidia_classification_archive_struct dl_nvidia_classification_calib_archive_arr[NoOfCamera_for_subprogram];
dl_nvidia_classification_archive_struct dl_nvidia_classification_infer_archive_arr[NoOfParts_for_subprogram];
using json = nlohmann::json;
using namespace std;

namespace ns_dl_nvidia_classification
{



Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "qualviz");


string xmlSnippet;

std::unique_ptr<DNNModel> dl_classify_model_1 = std::make_unique<DNNModel>();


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
 * THE VERDICT: the number of NOK readings -- 0 or 1, because a classifier
 * gives one class per frame -- against this feature's own Min and Max. That
 * is what the Model panel's help promises ("Min 0 / Max 0 fails the part on
 * any NOK class") and what segmentation does with its NOK region count.
 *
 * It is NOT set_ftri_mparams_as_true_false, which this used to go through.
 * That one fails a part whose value is <= 0, a rule written for features
 * whose value is a measured size, so applied to a COUNT of defects it is
 * exactly inverted: a frame read as a NOK class (count 1) PASSED the part,
 * and a frame read as an OK class or an ignored one (count 0) FAILED it.
 * Inverting a classifier is the one failure that ships a bad part while the
 * overlay reads right -- a false FAIL costs an inspection, a false PASS
 * costs the customer.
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
 * A part NOTHING judged: no model, a class with no output assigned, an
 * exception. Never a pass, and never judged against Min/Max either -- a
 * feature with Min 1 would otherwise let a part nothing looked at through.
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

void get_current_program_info(dl_nvidia_classification_archive_struct *&info1_out, features *ftri, bool is_calib, int frame_idx)
{

    if (is_calib)
    {
        int idx = ftri->cam_id - 1;
        if (idx >= NoOfCamera_for_subprogram)
        {
            cout << "dl_nvidia_classification error : idx >= NoOfCamera_for_subprogram" << endl;
            idx = 0;
        }
        info1_out = &dl_nvidia_classification_calib_archive_arr[idx];
    }
    else
    {
        int idx = frame_idx;
        if (idx >= NoOfParts_for_subprogram)
        {
            cout << "dl_nvidia_classification error : idx >= NoOfParts_for_subprogram" << endl;
            idx = 0;
        }
        info1_out = &dl_nvidia_classification_infer_archive_arr[idx];
    }

    return;
}

// Step 1 : start the declaration of your caller
// talbros partA and partC Aug13 2onxx models feature  number is 6=double washer image and 7=single washer image


//*****************changes for int8 models start********************************
//bool is_model_loadedAfterAddingtoOSM(std::unique_ptr<DNNModel> &net, Mat &OverlayImage, features *ftri, bool &decision, bool is_calib){

//    if(net->net.empty()){
//        cout << "Model Empty : Feature is there. " << endl;
//        double fontScale = double(OverlayImage.cols) / 1024;
//        int fontthickness = double(OverlayImage.cols) / 409;
//        putText(OverlayImage, "Model : Not Loaded" ,  Point(100, 200), FONT_HERSHEY_DUPLEX, fontScale, Scalar(0,0,255), fontthickness);

//        ftri->recycleDecision = true;
//        double output_val = 0;
//        set_ftri_mparams(output_val, ftri, decision, is_calib, OUTPUT_TRUE_FALSE);
//        return false;
//    }
//    return true;
//}

bool is_model_loadedAfterAddingtoOSM(std::unique_ptr<DNNModel> &net, Mat &OverlayImage,
                                      features *ftri, bool &decision, bool is_calib)
{
    bool model_empty = !net->ready();

    if (model_empty) {
        cout << "Model Empty : Feature is there." << endl;
        double fontScale     = double(OverlayImage.cols) / 1024;
        int    fontthickness = double(OverlayImage.cols) / 409;
        putText(OverlayImage, "Model : Not Loaded",
                Point(100, 200), FONT_HERSHEY_DUPLEX,
                fontScale, Scalar(0, 0, 255), fontthickness);
        ftri->recycleDecision = true;
        set_ftri_mparams(0, ftri, decision, is_calib, OUTPUT_TRUE_FALSE);
        return false;
    }
    return true;
}

//*****************changes for int8 models end********************************
int pred_classification_09oct(cv::Mat img, unique_ptr<DNNModel> &net, int img_size,
                                Rect rt,  bool display, int port, bool USE_API)
{
    Mat crp_img = img;
    Size org_img_size = img.size();
    int w = img_size, h = img_size;
    if (display)
    {
        display_img(" DL : input final image", img, Size(600, 600));
    }
    if (img.channels() == 1)
    {
        cvtColor(img, img, COLOR_GRAY2BGR);
    }
    cout << "img.channels() after processing" << img.channels() << endl;
    resize(img, img, Size(w, h));

    {
        cv::Point class_idx;
        img = dnn::blobFromImage(img, 1.0 / 255, Size(w, h), Scalar(0));
        net->net.setInput(img);
        std::lock_guard<std::mutex> lock(net->mtx); // lock the mutex
        cv::Mat output = net->net.forward();
        cv::minMaxLoc(output, nullptr, nullptr, nullptr, &class_idx);
        std::cout << endl
                    << "class idx check :" << class_idx.x << std::endl;
        if (class_idx.x == 1)
        {
            //        part_type = "bottom";
            return 1;
        }
        else
        {
            //        part_type = "top";
            return 0;
        }
    }
}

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




//*****************changes for int8 models start********************************

//void load_cls_model_in_memory(string onnx_path, int inf_port, const QString &ftr_type,  std::unique_ptr<DNNModel> &exec_net, bool USE_API = true)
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
//    if (USE_API)
//    {
//        cout << "inf_port :" << inf_port << endl;
//        httplib::Client cli("localhost", inf_port);
//        // Build JSON body
//        nlohmann::json path_data;
//        path_data["onnx_path"] = onnx_path;
//        // Prepare request
//        httplib::Request req;
//        req.method = "POST";
//        req.path = "/load_dnn_model_to_struct";
//        req.set_header("Content-Type", "application/json");
//        req.body = path_data.dump();
//        // Send request
//        auto res = cli.send(req);
//        if (res)
//        {
//            std::cout << "Response: " << res->status << " " << res->body << std::endl;
//        }
//        else
//        {
//            std::cerr << "Request failed" << std::endl;
//        }
//    }
//    else
//    {
//            exec_net->net = dnn::readNetFromONNX(onnx_path);
//        int device_count = cv::cuda::getCudaEnabledDeviceCount();
//        cout << "device_count : " << device_count << endl;
//        if (device_count > 0)
//        {
//            exec_net->net.setPreferableBackend(dnn::DNN_BACKEND_CUDA);
//            exec_net->net.setPreferableTarget(dnn::DNN_TARGET_CUDA);
//        }
//        else
//        {
//            cout << "Loading models in CPU :" << ftr_type.toStdString() << endl;
//        }

//        Mat img = Mat(im_s, im_s, CV_8UC3, Scalar(0));
//        Mat blob = cv::dnn::blobFromImage(img, 1.0 / 255.0, cv::Size(im_s, im_s), Scalar(), true, false);
//        if (blob.dims != 4)
//        {
//            std::cerr << "Error: Incorrect blob shape. Expected 4 dimensions (NCHW), but got " << blob.dims << std::endl;
//            return;
//        }
//        std::lock_guard<std::mutex> lock(exec_net->mtx);
//        exec_net->net.setInput(blob);
//        std::cout << "Set input successfully." << std::endl;
//        exec_net->net.forward();
//    }
//}

/*
 * `wanted` is the engine the recipe asked for (sParam[2]); Backend::None means
 * no preference, which races them exactly as this always did.
 */
void load_cls_model_in_memory(string onnx_path, int inf_port, const QString &ftr_type, std::unique_ptr<DNNModel> &exec_net, bool USE_API = true,
                              dl_backend::Backend wanted = dl_backend::Backend::None)
{
    cout << " onnx_path :" << onnx_path << endl;

    size_t pos = onnx_path.find_last_of("/\\");
    string filename = (pos == string::npos) ? onnx_path : onnx_path.substr(pos + 1);

    /*
     * Input size and class count, from the file NAME.
     *
     * The donor's convention: "224_2_whatever.onnx" is 224x224 with 2
     * classes. It held when a developer put the file on the machine by hand.
     * It does not hold now the operator uploads the model through the UI,
     * where the file is called whatever the person who trained it called it.
     *
     * So these are a starting guess only, and the real values are read back
     * from the model's own input and output shapes below, as segmentation
     * does. The guess still has to survive a name it cannot parse: `stoi`
     * threw out of this function on anything not starting with three digits,
     * past the caller's try/catch, and took the inspection down with it.
     */
    int num_classes = 1;
    try {
        num_classes = (std::stoi(filename.substr(4, 1)) == 2) ? 2 : 1;
    } catch (...) {
        num_classes = 1;
    }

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

    exec_net->num_classes = num_classes;
    cout << "num_classes : " << num_classes << endl;

    struct stat st = {0};
    cout << "filename : " << filename << endl;

    int channels = 3;
    exec_net->channels = channels;

    exec_net->img_size = im_s;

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
                    exec_net->do_preprocessing = true;
                    exec_net->thresh           = prep_json.value("thresh",          0);
                    exec_net->offsetLow        = prep_json.value("offsetLow",       0);
                    exec_net->offsetHigh       = prep_json.value("offsetHigh",      0);
                    exec_net->isHollow         = prep_json.value("isHollow",        false);
                    exec_net->thresh_type      = prep_json.value("thresh_type",     "");
                    exec_net->fithull          = prep_json.value("fitHull",         false);
                    exec_net->contIdx          = prep_json.value("contIdx",         0);
                    exec_net->withBackground   = prep_json.value("withBackground",  false);
                    cout << "exec_net->thresh_type: " << exec_net->thresh_type << endl;
                } else {
                    exec_net->do_preprocessing = false;
                }
            } catch (const std::exception &e) {
                std::cerr << "Failed to parse preprocessing.json: " << e.what() << std::endl;
            }
        } else {
            exec_net->do_preprocessing = false;
        }
    } else {
        exec_net->do_preprocessing = false;
    }

    /*
     * Load the model into the engines this board has, time each, keep the one
     * the recipe asked for -- or the fastest that agrees, when it asked for
     * none.
     *
     * This replaces a test on the file NAME -- "INT8" anywhere in the path
     * meant ONNX Runtime, anything else meant OpenCV dnn. That was a guess
     * about the file's contents made from its name, and the name now comes
     * from whoever trained the model rather than from a convention. The race
     * asks the file instead, and asks this board rather than assuming.
     *
     * Every engine is loaded, so for a moment the model is in memory more
     * than once; the losers are released before this returns. See
     * BackendRace.h for why agreement is checked before speed is looked at.
     */
    {
        using dl_backend::Backend;

        // A reload must not keep any part of the old model.
        exec_net->net = cv::dnn::Net();
        exec_net->ort_session.reset();
        exec_net->ov.reset();
        exec_net->backend = Backend::None;
        exec_net->dnn_ms = exec_net->ort_ms = exec_net->ov_ms = -1.0;
        exec_net->engine_note.clear();

        /*
         * THE MODEL BYTES, de-obfuscated, read once for every engine.
         *
         * Both engines used to be handed `onnx_path` and left to open it
         * themselves. An uploaded model carries +195 on every byte -- the
         * first is 0xcb where a ModelProto's is 0x08 -- so neither could
         * parse it: the race ended in Backend::None and the feature failed
         * every part with "Model : Not Loaded". Only a model placed on disk
         * by hand, already plain, ever loaded. Segmentation had this right;
         * this is the same code, which is why it is in one place now.
         *
         * Defensive both ways: a buffer that already starts 0x08 is passed
         * through untouched, so a plain file keeps working.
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

        /*
         * Per load, not static: a session keeps its own copy of the options,
         * and a static would gain another CUDA provider on every reload. The
         * Env is the file-scope one, constructed before the model that holds
         * the session and so destroyed after it -- a session outliving its
         * Env is a crash on shutdown.
         */
        Ort::SessionOptions ort_opts;
        ort_opts.SetIntraOpNumThreads(3);
        ort_opts.SetInterOpNumThreads(1);
        ort_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        ort_opts.AddConfigEntry("session.memory.enable_memory_arena_shrinkage", "cpu:0");

        try {
            /*
             * CUDA where this ONNX Runtime has it (the Jetson; see
             * vision/dl/OrtDevice.h), else the settings above (the Pi). A GPU
             * that cannot take the model falls back to them.
             *
             * TensorRT waits for this feature to be ported to per-feature
             * models: its engine is built in the background and swapped in,
             * as segmentation does.
             */
            if (ort_device::available(ort_device::Provider::Cuda)) {
                try {
                    Ort::SessionOptions gpu = ort_opts.Clone();
                    ort_device::appendCuda(gpu);
                    exec_net->ort_session = std::make_unique<Ort::Session>(
                        ort_env, model_bytes.data(), model_bytes.size(), gpu);
                    // The global holder is destroyed after CUDA at exit.
                    static std::once_flag once;
                    std::call_once(once, [&exec_net] {
                        ort_device::atExit([&exec_net] { (void)exec_net.release(); });
                    });
                    cout << "Classification model on the GPU (CUDA)" << endl;
                } catch (const Ort::Exception& e) {
                    cerr << "Classification model could not load on the GPU, "
                            "using the CPU: " << e.what() << endl;
                }
            }
            if (!read_error.empty())
                throw std::runtime_error(read_error);
            if (!exec_net->ort_session)
                exec_net->ort_session = std::make_unique<Ort::Session>(
                    ort_env, model_bytes.data(), model_bytes.size(), ort_opts);
            ort.loaded = true;
        } catch (const std::exception& e) {
            exec_net->ort_session.reset();
            ort.loadError = e.what();
        }

        /*
         * The model's real input size and tensor names, now there is a
         * session to ask. The names were hardcoded to "x" and
         * "softmax_1.tmp_0", which are PaddleClas's; a model exported by
         * anything else failed at Run() with an invalid name, and nothing
         * read the input size off the graph at all.
         */
        if (ort.loaded) {
            try {
                const auto shape = exec_net->ort_session->GetInputTypeInfo(0)
                                       .GetTensorTypeAndShapeInfo().GetShape();
                if (shape.size() == 4) {
                    if (shape[1] == 1 || shape[1] == 3)
                        exec_net->channels = int(shape[1]);
                    const int64_t h = shape[2], w = shape[3];
                    if (h > 0 && w > 0) {
                        if (h != w)
                            cout << "Model wants a " << w << "x" << h
                                 << " input; this feature feeds a square one, so "
                                    "using " << h << endl;
                        exec_net->img_size = int(h);
                    }
                    // h or w <= 0 is a dynamic axis: the name's guess stands.
                }
                Ort::AllocatorWithDefaultOptions alloc;
                exec_net->input_name =
                    exec_net->ort_session->GetInputNameAllocated(0, alloc).get();
                exec_net->output_name =
                    exec_net->ort_session->GetOutputNameAllocated(0, alloc).get();
                cout << "Model tensors: in=" << exec_net->input_name
                     << " out=" << exec_net->output_name
                     << " size=" << exec_net->img_size
                     << " channels=" << exec_net->channels << endl;
            } catch (const std::exception& e) {
                cerr << "Could not read the model's shape, using the file name's "
                        "guess: " << e.what() << endl;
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
            dnn.loaded = true;
        } catch (const std::exception& e) {
            exec_net->net = cv::dnn::Net();
            dnn.loadError = e.what();
        }

        // ── Candidate 3: OpenVINO ────────────────────────────────────────
        /*
         * Absent in a build without the runtime, which is not an error: the
         * candidate stays unloaded with a reason, and the other two race as
         * they always did.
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

        std::vector<int64_t> in_shape = {1, exec_net->channels, im, im};
        const char* in_names[]  = { exec_net->input_name.c_str()  };
        const char* out_names[] = { exec_net->output_name.c_str() };

        if (ort.loaded) {
            ort.ms = dl_backend::medianMs([&] {
                Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(
                    OrtArenaAllocator, OrtMemTypeDefault);
                Ort::Value in = Ort::Value::CreateTensor<float>(
                    mem, (float*)blob.data, blob.total(),
                    in_shape.data(), in_shape.size());
                auto outs = exec_net->ort_session->Run(
                    Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
                const size_t n = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
                const float* d = outs[0].GetTensorMutableData<float>();
                ort.probe.assign(d, d + n);
            }, 5, 1, 1500.0, &ort.runError);
        }

        if (dnn.loaded) {
            dnn.ms = dl_backend::medianMs([&] {
                exec_net->net.setInput(blob);
                const cv::Mat out = exec_net->net.forward();
                const cv::Mat src = out.isContinuous() ? out : out.clone();
                cv::Mat flat;
                src.reshape(1, 1).convertTo(flat, CV_32F);
                dnn.probe.assign(flat.ptr<float>(), flat.ptr<float>() + flat.total());
            }, 5, 1, 1500.0, &dnn.runError);
        }

        if (ovc.loaded) {
            ovc.ms = dl_backend::medianMs([&] {
                const dl_openvino::Result r = dl_openvino::infer(
                    *exec_net->ov, (const float*)blob.data, in_shape);
                if (!r.ok)
                    throw std::runtime_error(r.error);
                const dl_openvino::Tensor& o = r.outputs.front();
                ovc.probe.assign(o.data, o.data + o.count);
            }, 5, 1, 1500.0, &ovc.runError);
        }

        // ── The verdict ──────────────────────────────────────────────────
        /*
         * An explicit choice in the recipe wins outright, PROVIDED that engine
         * actually loaded and ran. It is still cross-checked against ONNX
         * Runtime below, because choosing an engine is a performance decision
         * and must not become a correctness one.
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
                    /*
                     * Asked for, but its numbers do not match the reference.
                     * Honouring the request here would be honouring a wrong
                     * answer, so ONNX Runtime runs and the log says why.
                     */
                    char buf[192];
                    std::snprintf(buf, sizeof buf,
                                  "%s was chosen for this feature but disagrees "
                                  "with ONNX Runtime by %.3f, over the %.3f "
                                  "allowed - running ONNX Runtime instead",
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

        // Release the losers: a model costs one engine, not three.
        if (choice.backend != Backend::Ort) exec_net->ort_session.reset();
        if (choice.backend != Backend::Dnn) exec_net->net = cv::dnn::Net();
        if (choice.backend != Backend::OpenVino) exec_net->ov.reset();

        /*
         * How many classes the model actually has. The count came from one
         * character of the file name and was clamped to 1 or 2, so a
         * three-class model had its third class clipped off the argmax --
         * it could never be reported, and a part belonging to it was given
         * whichever of the first two scored higher.
         */
        const std::vector<float>& won =
            (choice.backend == Backend::Dnn)      ? dnn.probe
          : (choice.backend == Backend::OpenVino) ? ovc.probe
                                                  : ort.probe;
        if (!won.empty() && int(won.size()) != exec_net->num_classes) {
            cout << "Model gives " << won.size() << " class scores; the file name "
                    "said " << exec_net->num_classes << ". Using the model." << endl;
            exec_net->num_classes = int(won.size());
        }

        if (choice.backend == Backend::None) {
            cerr << "Classification model NOT LOADED: " << choice.reason << endl;
        } else {
            cout << "Classification engine: " << dl_backend::name(choice.backend)
                 << " -- " << choice.reason << endl;
            if (!choice.agreed)
                cerr << "WARNING: the engines do not agree on this model, so the "
                        "ones that differ from ONNX Runtime are not trusted with "
                        "it whatever their speed. The reason above names them. A "
                        "model wanted on a particular engine needs re-exporting "
                        "with operators that engine handles."
                     << endl;
        }
    }
}

//*****************changes for int8 models end********************************




void load_cls_model_from_path(const QString &ftr_type, String model_path)
{

    if (ftr_type.contains("dl_classify_model_1"))
    {
        ns_dl_nvidia_classification::load_cls_model_in_memory(model_path, 8001,ftr_type, ns_dl_nvidia_classification::dl_classify_model_1,false);
    }
    else
    {
        qWarning() << "Unknown feature name:" << ftr_type;
    }
}

//*****************changes for int8 models end********************************

//int pred_on_classification(cv::Mat img, unique_ptr<DNNModel> &net, int img_size,
//                                Rect rt,  bool display, int port, bool USE_API)
//{
//    Mat crp_img = img;
//    Size org_img_size = img.size();
//    int w = img_size, h = img_size;
//    if (display)
//    {
//        display_img(" DL : input final image", img, Size(600, 600));
//    }
//    if (img.channels() == 1)
//    {
//        cvtColor(img, img, COLOR_GRAY2BGR);
//    }
//    cout << "img.channels() after processing" << img.channels() << endl;
//    resize(img, img, Size(w, h));

//    if (USE_API)
//    {
//        httplib::Client cli("localhost", port);
//        httplib::Request req;
//        req.method = "POST";
//        req.path = "/classificationAPI";
//        req.headers = {
//            {"Content-Type", "application/octet-stream"},
//        };
//        std::vector<uchar> buffer;
//        cv::imencode(".png", img, buffer); // or ".jpg"

//        auto res = cli.Post(req.path.c_str(), reinterpret_cast<const char *>(buffer.data()), buffer.size(), "application/octet-stream");
//        if (res && res->status == 200)
//        {
//            json response_json = json::parse(res->body);
//            int class_idx = response_json["class_idx"].get<int>();
//            if (class_idx == 1)
//            {
//                //        part_type = "bottom"; class A
//                return 1;
//            }
//            else
//            {
//                //        part_type = "top"; class B
//                return 0;
//            }
//        }
//    }
//    else
//    {
//        cv::Point class_idx;
//        img = dnn::blobFromImage(img, 1.0 / 255, Size(w, h), Scalar(0));
//        net->net.setInput(img);
//        std::lock_guard<std::mutex> lock(net->mtx); // lock the mutex
//        cv::Mat output = net->net.forward();
//        cv::minMaxLoc(output, nullptr, nullptr, nullptr, &class_idx);
//        std::cout << endl
//                    << "class idx check :" << class_idx.x << std::endl;
//        if (class_idx.x == 1)
//        {
//            //        part_type = "bottom";
//            return 1;
//        }
//        else
//        {
//            //        part_type = "top";
//            return 0;
//        }
//    }
//}

int pred_on_classification(cv::Mat img, unique_ptr<DNNModel> &net, int img_size,
                           Rect rt, bool display, int port, bool USE_API)
{
    Size org_img_size = img.size();
    int w = img_size, h = img_size;

    if (display)
        display_img("DL : input final image", img, Size(600, 600));

    if (img.channels() == 1)
        cvtColor(img, img, COLOR_GRAY2BGR);

    cout << "img.channels() after processing: " << img.channels() << endl;
    cv::resize(img, img, cv::Size(w, h));

    // Whichever engine the feature settled on at load time; see BackendRace.h.
    if (net->backend == dl_backend::Backend::OpenVino && net->ov) {
        // ── OpenVINO ────────────────────────────────────────────────────
        /*
         * The ONNX Runtime branch's preprocessing, byte for byte: convertTo
         * then blobFromImage with no second scale and no channel swap. The
         * engines are interchangeable only while what reaches them is, and
         * the load-time agreement check compared them on exactly this blob.
         */
        cv::Mat float_img;
        img.convertTo(float_img, CV_32F, 1.0 / 255.0);

        cv::Mat blob;
        cv::dnn::blobFromImage(float_img, blob);  // NCHW, no mean sub

        const std::vector<int64_t> input_shape = {1, 3, h, w};

        const auto t_start = std::chrono::high_resolution_clock::now();
        dl_openvino::Result result;
        {
            std::lock_guard<std::mutex> lock(net->mtx);
            result = dl_openvino::infer(*net->ov, (const float*)blob.data,
                                        input_shape);
        }
        const auto t_end = std::chrono::high_resolution_clock::now();
        cout << "OpenVINO forward: "
             << std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count()
             << " ms" << endl;

        if (!result.ok || result.outputs.empty()) {
            cerr << "OpenVINO returned no class scores: " << result.error << endl;
            return -1;
        }
        const dl_openvino::Tensor& scores = result.outputs.front();
        const int num_cls = std::min(net->num_classes, int(scores.count));
        if (num_cls < 1) {
            cerr << "OpenVINO returned no class scores" << endl;
            return -1;
        }
        const float* out = scores.data;

        int   max_idx = 0;
        float max_val = out[0];
        for (int i = 1; i < num_cls; i++) {
            if (out[i] > max_val) {
                max_val = out[i];
                max_idx = i;
            }
        }

        cout << "OpenVINO class: " << max_idx;
        for (int i = 0; i < num_cls; i++)
            cout << " | class" << i << "=" << out[i];
        cout << endl;

        return max_idx;
    }
    if (net->backend == dl_backend::Backend::Ort && net->ort_session) {
        // ── ONNX Runtime ────────────────────────────────────────────────
        cv::Mat float_img;
        img.convertTo(float_img, CV_32F, 1.0 / 255.0);

        cv::Mat blob;
        cv::dnn::blobFromImage(float_img, blob);  // NCHW, no mean sub

        std::vector<int64_t> input_shape = {1, 3, h, w};

        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info,
            (float*)blob.data,
            blob.total(),
            input_shape.data(),
            input_shape.size());

        // The model's own names, read off the graph at load; these used to
        // be PaddleClas's "x" / "softmax_1.tmp_0" and any other exporter's
        // model failed here with an invalid name.
        const char* input_names[]  = { net->input_name.c_str()  };
        const char* output_names[] = { net->output_name.c_str() };

        auto t_start = std::chrono::high_resolution_clock::now();

        std::vector<Ort::Value> outputs;
        {
            std::lock_guard<std::mutex> lock(net->mtx);
            outputs = net->ort_session->Run(
                Ort::RunOptions{nullptr},
                input_names,  &input_tensor, 1,
                output_names, 1);
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        cout << "ONNX Runtime forward: "
             << std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count()
             << " ms" << endl;

        float* out      = outputs[0].GetTensorMutableData<float>();
        int    num_cls  = net->num_classes;

        // Argmax
        int   max_idx = 0;
        float max_val = out[0];
        for (int i = 1; i < num_cls; i++) {
            if (out[i] > max_val) {
                max_val = out[i];
                max_idx = i;
            }
        }

        cout << "ORT class: " << max_idx;
        for (int i = 0; i < num_cls; i++)
            cout << " | class" << i << "=" << out[i];
        cout << endl;

        return max_idx;
    }
    else {
        // ── OpenCV dnn ───────────────────────────────────────────
        img = dnn::blobFromImage(img, 1.0/255, Size(w, h), Scalar(0));
        net->net.setInput(img);

        cv::Mat output;
        auto t_start = std::chrono::high_resolution_clock::now();
        {
            std::lock_guard<std::mutex> lock(net->mtx);
            output = net->net.forward();
        }
        auto t_end = std::chrono::high_resolution_clock::now();
        cout << "OpenCV dnn forward: "
             << std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count()
             << " ms" << endl;

        /*
         * The winning class, by the same rule the ONNX Runtime branch uses.
         *
         * This returned `class_idx.x == 1 ? 1 : 0`, which folded every class
         * above the second onto class 0 -- the donor had exactly two classes
         * named "top" and "bottom" and the two branches did not have to
         * match. They do now: the engine is chosen by a stopwatch, so the
         * two paths have to be the same function or the verdict depends on
         * which one happened to be quicker on the day.
         */
        const cv::Mat src = output.isContinuous() ? output : output.clone();
        cv::Mat flat;
        src.reshape(1, 1).convertTo(flat, CV_32F);

        const int num_cls = std::min(net->num_classes, int(flat.total()));
        if (num_cls < 1) {
            cerr << "OpenCV dnn returned no class scores" << endl;
            return -1;
        }
        const float* out = flat.ptr<float>();

        int   max_idx = 0;
        float max_val = out[0];
        for (int i = 1; i < num_cls; i++) {
            if (out[i] > max_val) { max_val = out[i]; max_idx = i; }
        }

        cout << "OpenCV dnn class: " << max_idx;
        for (int i = 0; i < num_cls; i++)
            cout << " | class" << i << "=" << out[i];
        cout << endl;

        return max_idx;
    }

    return 0;
}

//*****************changes for int8 models end********************************



double dl_classify_model_1_caller(Mat _img, Rect rt, common_variables1_args &camera_info1, Mat &OverlayImage, features *ftri, bool &decision, bool is_calib, int frame_idx)
{

    dl_nvidia_classification_archive_struct *program_info1_ptr;
    get_current_program_info(program_info1_ptr, ftri, is_calib, frame_idx);

    // Step 2 : retrieve the structure you need to pass to the function

    int port = 8001;
    double output_val = -1;

    std::unique_ptr<DNNModel> &net = dl_classify_model_1;

    /*
     * The model the operator uploaded for THIS feature.
     *
     * sParam[4] is where the upload command writes it (see
     * XmlProgramRepository::updateModel). The path that used to be here was
     * the donor's own and does not exist on this machine, so the feature ran
     * whatever happened to be loaded already -- or nothing at all.
     */
    const string uploaded_path =
        ftri->sParam.size() > 4 ? ftri->sParam[4].trimmed().toStdString() : string();

    /*
     * THE QUANTIZED COPY, when the operator asked for one and it is valid.
     *
     * sParam[3] is "fp16", "int8" or empty, the same slot and the same words
     * as segmentation. modelToRun gives back the uploaded FP32 model unless
     * the copy exists AND its sidecar still records the SHA-256 of this exact
     * file -- so a model retrained and re-uploaded under the same name cannot
     * go on being inspected with the old weights. A missing or stale copy
     * degrades to FP32 and says so, which is a slower inspection and never a
     * wrong one.
     *
     * Measured on this Pi, on a 512x512 ResNet-class classifier: INT8 about
     * twice as fast as FP32, outputs moving by under 0.01. FP16 gains nothing
     * on a CPU with no half-precision kernels, which the Model panel's help
     * says plainly rather than leaving the operator to find out.
     */
    const dl_quantize::Precision precision = dl_quantize::precisionFromName(
        ftri->sParam.size() > 3 ? ftri->sParam[3].trimmed().toStdString()
                                : std::string());
    std::string precision_note;
    const string onnx_path =
        uploaded_path.empty()
            ? uploaded_path
            : dl_quantize::modelToRun(uploaded_path, precision, &precision_note);

    /*
     * WHICH ENGINE executes it: sParam[2] -- "dnn", "openvino", "ort", or
     * empty for no preference, which races them as this always did. Same slot
     * and same words as segmentation, so one dropdown serves both.
     *
     * Independent of the precision above: every engine runs the quantized
     * copies too, and the race cross-checks whichever file is being run.
     */
    const dl_backend::Backend wanted = dl_backend::requested(
        ftri->sParam.size() > 2 ? ftri->sParam[2].trimmed().toStdString()
                                : std::string());

    /*
     * Reload when this feature points at a different file, OR AT A DIFFERENT
     * ENGINE. The session is one global, so two classification features with
     * different models take turns loading -- seconds per frame. Correct, but
     * slow enough to notice: give each model its own feature, or share one
     * model between them.
     *
     * The engine belongs in this key because the engine is what was loaded:
     * keying on the path alone, choosing an engine changed the recipe and
     * nothing else -- the session already in memory kept running and the
     * journal kept naming the old engine, with no way to tell from the
     * outside that the choice had been ignored. Segmentation keys its model
     * cache the same way.
     *
     * The path in the key is the RESOLVED one, so turning a quantized copy on
     * or off, or invalidating one by re-uploading its source, reloads too.
     */
    static string loaded_path;
    static dl_backend::Backend loaded_engine = dl_backend::Backend::None;
    const bool model_empty = !net->ready();
    if (!onnx_path.empty() && (model_empty || loaded_path != onnx_path ||
                               loaded_engine != wanted)) {
        cout << "Loading classification model: " << onnx_path << endl;
        if (!precision_note.empty())
            cout << "  " << precision_note << endl;
        load_cls_model_in_memory(onnx_path, 8001, "dl_classify_model_1", net,
                                 false, wanted);
        loaded_path = onnx_path;
        loaded_engine = wanted;
    }

    /*
     * No model means NOT INSPECTED, which is a FAIL.
     *
     * is_model_loadedAfterAddingtoOSM sets recycleDecision, which carries the
     * previous part's verdict forward -- so an unloaded model would pass every
     * part behind one good one. The Model panel's help promises the opposite,
     * and a part nothing looked at must never pass.
     */
    if (uploaded_path.empty() || !net || !net->ready()) {
        const QString why = uploaded_path.empty()
                                ? QStringLiteral("No model uploaded")
                                              : QStringLiteral("Model : Not Loaded");
        ftri->result = why;
        if (!OverlayImage.empty())
            cv::putText(OverlayImage, why.toStdString(), cv::Point(25, 45),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        /*
         * Once. This failed the part and counted the defect itself and THEN
         * called set_ftri_mparams, which did both again: one unloaded model
         * added two to defectCount, so the NOK tally climbed at twice the
         * rate of the parts.
         */
        judge_not_inspected(ftri, decision);
        return -1;
    }

    cout << "Read Image" << _img.channels() << endl;

    string folderPath = "/home/qualviz/Desktop/QualViz/Saved_images/part_b_cam1_dl";

    try{
        cout << "Read Image channels" << _img.channels() << endl;

        json body;
        int conf_threshold = ftri->cParam[0];
        int min_area = ftri->cParam[1];
        bool display = ftri->cParam[2];
        int threshold_val = ftri->cParam[3];
        int offset_low = ftri->cParam[4];
        int offset_high = ftri->cParam[5];

        // Developer settings read from pp file
        bool do_preprocessing = net->do_preprocessing;
        string thresh_type = net->thresh_type;
        int contIdx = net->contIdx;
        bool isHollow = net->isHollow;
        bool fithull = net->fithull;
        bool withBackground = net->withBackground;

        Mat mask;
        Mat sel_roi_im = _img(rt).clone();
        Rect bbox = Rect(0, 0, sel_roi_im.cols, sel_roi_im.rows);

        print_size("sel_roi_im",sel_roi_im);
        Mat sqaure_dl_img;
        if (do_preprocessing)
            sqaure_dl_img = apply_preprocessing(sel_roi_im, mask,
                                                threshold_val, // thresh
                                                thresh_type,      // thresh_type
                                                offset_high,
                                                offset_low,   // offsetLow
                                                contIdx,             // contIdx
                                                isHollow,         // isHollow
                                                fithull,          // fitHull
                                                withBackground,// withBackground
                                                bbox,
                                                display);
        else {
            sqaure_dl_img = sel_roi_im.clone();
        }

        if(display)
            display_img("sqaure_dl_img",sqaure_dl_img);

        print_size("sqaure_dl_img",sqaure_dl_img);
        int img_size = net->img_size;

        print_size("sqaure_dl_img",sqaure_dl_img);
        // these are of size of masks irrepection of model, preprocessing B.Box
        int code_out;
        bool USE_API = false;
        code_out =  pred_on_classification(sqaure_dl_img, net, img_size,rt,display, port,USE_API);


        /*
         * What the class the model picked MEANS for this part.
         *
         * The donor hardcoded two class names and called class 0 "Top": true
         * only for the part it was written for. The operator's table says what
         * each class of THIS model means -- its name, and whether it is OK,
         * NOK or not looked at. A table naming a different model file is out
         * of date, so the model's own defaults stand instead.
         *
         * Numbering::Labels, because `code_out` is the position in the score
         * vector the argmax picked and position 0 is a class -- the first one
         * the model was taught. The table was being built the segmentation
         * way, where plane 0 is the background and is dropped, so class 0 was
         * missing from it: every part of that class failed as "not assigned",
         * and the editor could not be used to assign it because it was not in
         * the list. See src/vision/dl/ModelClasses.h.
         */
        model_classes::ClassTable table;
        const int slot = model_classes::tableSlot(ftri->tPick);
        /*
         * uploaded_path, not onnx_path: the table was written when the
         * operator uploaded the model, and a quantized copy of that model is
         * the same classes under a different file name. Comparing against the
         * file being RUN would throw the operator's assignments away the
         * moment a quantized copy was switched on, and every part would come
         * back "not assigned" -- a FAIL with no way to see why.
         */
        bool haveTable = slot >= 0 && slot < (int)ftri->tParam.size() &&
                         model_classes::fromJson(ftri->tParam[slot], &table) &&
                         table.model.toStdString() == uploaded_path &&
                         !table.classes.empty();
        if (!haveTable)
            table = model_classes::defaultTable(
                QString::fromStdString(uploaded_path),
                model_classes::Numbering::Labels);

        const model_classes::ClassInfo* picked = nullptr;
        for (const model_classes::ClassInfo& info : table.classes)
            if (info.id == code_out)
                picked = &info;

        QString label;
        cv::Scalar colour(0, 255, 0);
        if (!picked) {
            /*
             * The model reported a class the table does not describe -- an
             * upload that half-applied, or a model swapped under a saved
             * table. Nothing here knows whether it is good, so it FAILS.
             */
            label = QStringLiteral("Class %1 not assigned").arg(code_out);
            colour = cv::Scalar(0, 0, 255);
            /*
             * Which is unfixable from the editor while the class is missing
             * from the stored table, so the journal says what to do about it.
             * A table written before this feature numbered a classifier's
             * classes correctly has no class 0 in it at all.
             */
            static std::set<int> told;
            if (told.insert(code_out).second)
                cerr << "The class outputs saved for this feature do not list "
                        "class " << code_out << ", so every part of that class "
                        "FAILS. Upload the model again to rebuild the list, "
                        "then choose what each class means with Assign outputs."
                     << endl;
            output_val = -1;            // judged below: not inspected
        } else if (picked->output == model_classes::Output::Ignore) {
            label = picked->name + QStringLiteral(" (ignored)");
            output_val = 0;                 // nothing to judge, nothing counted
        } else if (picked->output == model_classes::Output::Nok) {
            label = picked->name + QStringLiteral(" (NOK)");
            colour = cv::Scalar(0, 0, 255);
            output_val = 1;                 // one NOK reading
        } else {
            label = picked->name + QStringLiteral(" (OK)");
            output_val = 0;
        }
        ftri->result = label;

        double fontScale = double(OverlayImage.cols) / 1024;
        cv::Point text_position(50, 50);
        int fontThickness = 4;
        int fontFace = cv::FONT_HERSHEY_SIMPLEX;
        cv::putText(OverlayImage, label.toStdString(), text_position, fontFace,
                    fontScale, colour, fontThickness, cv::LINE_AA);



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
     * output_val is the NOK READING COUNT -- 0 or 1 -- or -1 when nothing
     * judged this part (no output assigned to the class the model reported,
     * or an exception on the way). See judge_nok_count.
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
// static dl_nvidia_classification dl_nvidia_classification_dummy;
// below is the sample code to use this class in main.cpp; update this code according to your changes

/*



#------------------------ Sample 1. Measure MeasureDimension caller -----------------

#include "dl_nvidia_classification.h"
double Measure_caller(Mat _img, Rect rt, Mat& OverlayImage, string img_name){
Measure(_img, rt, OverlayImage, ns_dl_nvidia_classification::xmlSnippet);
return 1;
}

double MeasureDimension_caller(Mat _img, Rect rt, Mat& OverlayImage, string img_name){
MeasureDimension(_img, rt, OverlayImage, ns_dl_nvidia_classification::xmlSnippet);
return 1;
}


#------------------------ Sample 2. Individual fn caller -----------------

#include "dl_nvidia_classification.h"
int templatefn_caller(Mat _img, Rect rt, Mat& OverlayImage, string img_name){

ns_dl_nvidia_classification::dl_nvidia_classification_args info1;
ns_dl_nvidia_classification::templatefn(_img, rt, info1, OverlayImage);

cvtColor(_img, _img, COLOR_GRAY2BGR);
hconcat(_img, OverlayImage, OverlayImage);

return 1;

}
}


*/

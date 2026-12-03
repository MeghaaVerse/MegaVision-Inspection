#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace ns_sv_preprocessing {

enum class Op : int {
    Manual=10, Otsu=11, ColorThreshold=12,
    Erode=20, Dilate=21, Open=22, Close=23, Gradient=24, ExtractBorder=25, TopHat=26, BlackHat=27,
    Gaussian=30, Median=31, Sharpen=32, EdgeEnhance=33,
    SobelX=40, SobelY=41, Laplacian=42, Canny=43, AutoCanny=44,
    Normalize=50, CLAHE=51, HistStretch=52, ComponentSize=53, HistEqualize=54, GrayNormalize8=55,
    ExtractColorPlane=60, BGR2Gray=61,
    Mirror=70, Rotate=71, CropROI=72, Affine=73, Perspective=74
};

struct sv_preprocessing_step {
    Op op = Op::Manual;
    bool enabled = true;
    int min_thresh = 40, max_thresh = 180;
    bool part_dark = false;
    // Color threshold operates on three channels of BGR or HSV, according to color_space (0=BGR,1=HSV).
    int color_space = 1;
    cv::Scalar color_min = cv::Scalar(0,0,0), color_max = cv::Scalar(179,255,255);
    int kernel_size = 3, kernel_shape = 0, iterations = 1; // shape 0=rect 1=ellipse 2=cross
    double sigma = 0.0;
    double strength = 1.0; // sharpen/edge enhance gain
    double threshold1 = 50, threshold2 = 150; // Canny
    double clip_limit = 2.0;
    int tile_size = 8;
    double norm_low = 0, norm_high = 255;
    double stretch_low_percent = 1, stretch_high_percent = 99;
    int component_min_area = 20; // inclusive, in pixels
    int component_max_area = 0; // 0 = unlimited
    int component_connectivity = 8; // 4 or 8 neighborhood
    bool component_invert = false; // foreground is black when true
    int color_channel = 0; // 0=B, 1=G, 2=R
    int flip_code = 1; // 0=vertical 1=horizontal -1=both
    double angle_deg = 0;
    double scale = 1;
    cv::Rect crop = cv::Rect(); // coordinates relative to current image
    cv::Matx23d affine = cv::Matx23d::eye();
    cv::Matx33d perspective = cv::Matx33d::eye();
    // Transformations retain original canvas size except CropROI.
};

struct sv_preprocessing_args {
    // Legacy fallback: when steps is empty, use mode 0=manual range or 1=Otsu.
    int threshold_mode = 0;
    int min_thresh = 40, max_thresh = 180;
    bool part_dark = false;
    bool display = true;
    std::vector<sv_preprocessing_step> steps;
    cv::Mat processed_image; // ROI-local processed output; is not inserted into OverlayImage
    cv::Rect processed_roi;  // clipped initial ROI in input coordinates
    std::vector<cv::Mat> stage_previews; // populated only when collect_previews is true
    bool collect_previews = false;
    std::string last_error;
};

bool run_pipeline(const cv::Mat& input, const std::vector<sv_preprocessing_step>& steps,
                  cv::Mat& output, std::string& error, std::vector<cv::Mat>* previews = nullptr);

double sv_preprocessing(cv::Mat _img, cv::Rect rt, sv_preprocessing_args& info1,
                        cv::Mat& OverlayImage, std::string filename);

double sv_preprocessing_caller(cv::Mat _img, cv::Rect rt,
                               cv::Mat& OverlayImage, std::string img_name);

} // namespace ns_sv_preprocessing

// datamatrix_detector.cpp - OPTIMIZED VERSION
#include "DataMatrixDetector.h"
#include <iostream>
#include <chrono>

DataMatrixDetector::DataMatrixDetector()
    : debug_mode_(false),
      timeout_ms_(1000),     // VizBot: scan deadline, see the header (fixture_tool: 30)
      min_size_(20),         // INCREASED: minimum 20x20 pixels (was 10)
      max_size_(800) {       // REDUCED: maximum 800x800 (was 1000)
}

DataMatrixDetector::~DataMatrixDetector() {
}

void DataMatrixDetector::saveDebugImage(const cv::Mat& image, const std::string& suffix) {
    if (debug_mode_ && !image.empty()) {
        std::string filename = "/tmp/datamatrix_debug_" + suffix + ".png";
        cv::imwrite(filename, image);
    }
}

cv::Mat DataMatrixDetector::preprocessForDataMatrix(const cv::Mat& image) {
    cv::Mat processed;

    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = image.clone();
    }

    // OPTIMIZATION: Downscale large images for faster scanning
    cv::Mat resized;
    double scale = 1.0;

    if (gray.cols > 800 || gray.rows > 800) {
        // Downscale to max 800px on longest side
        double max_dim = std::max(gray.cols, gray.rows);
        scale = 800.0 / max_dim;
        cv::resize(gray, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
        resized = gray;
    }

    // Enhance contrast
    cv::Mat enhanced;
    cv::equalizeHist(resized, enhanced);

    // Binary threshold
    cv::threshold(enhanced, processed, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    return processed;
}

std::vector<DataMatrixResult> DataMatrixDetector::detect(const cv::Mat& image, int x_offset, int y_offset) {
    if (image.empty()) return {};

    // The deadline inside detectBlocking() bounds this call -- see the
    // header for why this no longer runs on a detached thread.
    return detectBlocking(image, x_offset, y_offset);
}

std::vector<DataMatrixResult> DataMatrixDetector::detectBlocking(const cv::Mat& image, int x_offset, int y_offset) {
    std::vector<DataMatrixResult> results;

    if (image.empty()) return results;

    try {
        // OPTIMIZATION 1: Downscale large images
        cv::Mat gray;
        if (image.channels() == 3) {
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        } else {
            gray = image.clone();
        }

        double scale_factor = 1.0;
        cv::Mat working_image;

        // Downscale if image is too large
        if (gray.cols > 800 || gray.rows > 800) {
            double max_dim = std::max(gray.cols, gray.rows);
            scale_factor = 800.0 / max_dim;
            cv::resize(gray, working_image, cv::Size(), scale_factor, scale_factor, cv::INTER_AREA);
            std::cout << "  DataMatrix: Downscaled from " << gray.cols << "x" << gray.rows
                      << " to " << working_image.cols << "x" << working_image.rows << std::endl;
        } else {
            working_image = gray;
        }

        if (debug_mode_) saveDebugImage(working_image, "input");

        // Create dmtx image
        DmtxImage *dmtx_image = dmtxImageCreate(
            working_image.data,
            working_image.cols,
            working_image.rows,
            DmtxPack8bppK
        );

        if (!dmtx_image) {
            std::cerr << "Failed to create dmtx image" << std::endl;
            return results;
        }

        // Create decoder
        DmtxDecode *decoder = dmtxDecodeCreate(dmtx_image, 1);
        if (!decoder) {
            dmtxImageDestroy(&dmtx_image);
            std::cerr << "Failed to create dmtx decoder" << std::endl;
            return results;
        }

        // OPTIMIZATION 2: Configure for faster scanning
        dmtxDecodeSetProp(decoder, DmtxPropScanGap, 5);  // Increased gap (faster, less thorough)//CHANGED 3 TO  5
        dmtxDecodeSetProp(decoder, DmtxPropSymbolSize, DmtxSymbolShapeAuto);
        dmtxDecodeSetProp(decoder, DmtxPropEdgeMin, min_size_);
        dmtxDecodeSetProp(decoder, DmtxPropEdgeMax, max_size_);
        dmtxDecodeSetProp(decoder, DmtxPropEdgeThresh, 20);  // Higher threshold = faster

        // OPTIMIZATION 3: Strict timeout -- enforced by libdmtx itself: a
        // region search still running at the deadline returns NULL, and a
        // region found before it is always decoded (see the header).
        DmtxTime deadline = dmtxTimeAdd(dmtxTimeNow(), timeout_ms_);

        // Scan for Data Matrix codes
        DmtxRegion *region;
        int found_count = 0;
        const int MAX_CODES = max_codes_;  // BUGFIX: was a hardcoded literal 5 — see setMaxCodes()

        while ((region = dmtxRegionFindNext(decoder, &deadline)) != NULL) {
            // Decode the region
            DmtxMessage *message = dmtxDecodeMatrixRegion(decoder, region, DmtxUndefined);

            if (message) {
                DataMatrixResult result;
                result.type = "Data Matrix";
                result.data = std::string((char*)message->output, message->outputIdx);
                result.confidence = 1.0;

                // Get corner points
                DmtxVector2 p00, p10, p11, p01;
                p00.X = p00.Y = p10.Y = p01.X = 0.0;
                p10.X = p11.X = p11.Y = p01.Y = 1.0;

                dmtxMatrix3VMultiplyBy(&p00, region->fit2raw);
                dmtxMatrix3VMultiplyBy(&p10, region->fit2raw);
                dmtxMatrix3VMultiplyBy(&p11, region->fit2raw);
                dmtxMatrix3VMultiplyBy(&p01, region->fit2raw);

                // IMPORTANT: Scale coordinates back to original image size
                int scaled_x_offset = static_cast<int>(x_offset / scale_factor);
                int scaled_y_offset = static_cast<int>(y_offset / scale_factor);

                result.polygon.push_back(cv::Point(
                    static_cast<int>(p00.X / scale_factor) + x_offset,
                    static_cast<int>(p00.Y / scale_factor) + y_offset));
                result.polygon.push_back(cv::Point(
                    static_cast<int>(p10.X / scale_factor) + x_offset,
                    static_cast<int>(p10.Y / scale_factor) + y_offset));
                result.polygon.push_back(cv::Point(
                    static_cast<int>(p11.X / scale_factor) + x_offset,
                    static_cast<int>(p11.Y / scale_factor) + y_offset));
                result.polygon.push_back(cv::Point(
                    static_cast<int>(p01.X / scale_factor) + x_offset,
                    static_cast<int>(p01.Y / scale_factor) + y_offset));

                // Calculate bounding box
                if (!result.polygon.empty()) {
                    result.boundingBox = cv::boundingRect(result.polygon);
                }

                results.push_back(result);
                found_count++;

                std::cout << "  DataMatrix detected: \"" << result.data.substr(0, 30)
                         << (result.data.length() > 30 ? "..." : "") << "\"" << std::endl;

                dmtxMessageDestroy(&message);

                // Stop if we found enough codes
                if (found_count >= MAX_CODES) {
                    dmtxRegionDestroy(&region);
                    break;
                }
            }

            dmtxRegionDestroy(&region);
        }

        // Cleanup
        dmtxDecodeDestroy(&decoder);
        dmtxImageDestroy(&dmtx_image);

        if (found_count > 0) {
            std::cout << "  Total Data Matrix codes found: " << found_count << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "DataMatrix detection error: " << e.what() << std::endl;
    }

    return results;
}

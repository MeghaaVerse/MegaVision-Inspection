#ifndef VIZBOT_VISION_SOURCE_FRAME_H
#define VIZBOT_VISION_SOURCE_FRAME_H

/*  The full-resolution original behind a frame that was shrunk to fit.
 *
 *  Offline images are letterboxed to the camera geometry (CWidth x CHeight) so
 *  that ROIs drawn on the live camera land on the same place in a file. That is
 *  right for geometry and wrong for anything that reads fine detail: a 12 MP
 *  photo of a tray of meters fitted into 1332x990 loses about 9x its pixels,
 *  and the barcodes that the standalone code-detection tool reads at full size
 *  -- six on that tray -- became unreadable (zero).
 *
 *  So the shrink is remembered: whoever letterboxes a frame registers the
 *  original and the placement, and a tool that needs full resolution looks the
 *  frame up, reads its pixels from the original, and maps its results back into
 *  frame coordinates so the overlay and every other tool are unaffected. A live
 *  camera frame is never registered, so for it the lookup finds nothing and the
 *  frame itself is used, exactly as before.
 */

#include <optional>

#include <opencv2/core.hpp>

namespace source_frame {

struct Source
{
    cv::Mat full;                 // as read, before fitting
    double  scaleX = 1.0;         // frame = source * scale + offset
    double  scaleY = 1.0;
    cv::Point2d offset;

    cv::Point2f toFrame(const cv::Point2f &inSource) const
    {
        return cv::Point2f(static_cast<float>(inSource.x * scaleX + offset.x),
                           static_cast<float>(inSource.y * scaleY + offset.y));
    }

    cv::RotatedRect toSource(const cv::RotatedRect &inFrame) const
    {
        return cv::RotatedRect(
            cv::Point2f(static_cast<float>((inFrame.center.x - offset.x) / scaleX),
                        static_cast<float>((inFrame.center.y - offset.y) / scaleY)),
            cv::Size2f(static_cast<float>(inFrame.size.width  / scaleX),
                       static_cast<float>(inFrame.size.height / scaleY)),
            inFrame.angle);
    }
};

// `frame` is the fitted image handed on; `placed` is where `full` landed in it
// (letterbox::fit's out-parameter). Keeps the last few, so a frame that is
// still being processed is not forgotten by the next read.
void remember(const cv::Mat &frame, const cv::Mat &full, const cv::Rect &placed);

// The original behind `frame`, if it was registered. Matches the same buffer,
// or a copy of it with identical content.
std::optional<Source> lookup(const cv::Mat &frame);

} // namespace source_frame

#endif // VIZBOT_VISION_SOURCE_FRAME_H

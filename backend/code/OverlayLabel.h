#ifndef VIZBOT_VISION_OVERLAY_LABEL_H
#define VIZBOT_VISION_OVERLAY_LABEL_H

/*  Where a label goes for a box drawn on the overlay.
 *
 *  Just above the box's bounding rectangle, or just below it when there is no
 *  room above, and always inside the image.
 *
 *  The BOUNDING RECTANGLE rather than the polygon's first corner, because no
 *  detector promises which corner comes first -- the OCR donor anchored on
 *  polygon.front() and drew some labels across their own letters. Shared by OCR
 *  and code detection so both place text the same way.
 */

#include <algorithm>
#include <vector>

#include <opencv2/core.hpp>

inline cv::Point overlayLabelOrigin(const std::vector<cv::Point> &polygon,
                                    const cv::Size &textSize, int baseline,
                                    const cv::Size &imageSize)
{
    if (polygon.empty()) return cv::Point(0, textSize.height);

    const cv::Rect box = cv::boundingRect(polygon);
    const int margin = 4;

    int x = box.x;
    int y = box.y - margin - baseline;          // baseline sits above the box
    if (y - textSize.height < 0)                // no room above: go below it
        y = box.y + box.height + margin + textSize.height;

    x = std::max(0, std::min(x, imageSize.width  - textSize.width));
    y = std::max(textSize.height,
                 std::min(y, imageSize.height - baseline - 1));
    return cv::Point(x, y);
}

#endif // VIZBOT_VISION_OVERLAY_LABEL_H

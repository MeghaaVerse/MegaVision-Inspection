#pragma once
// ============================================================================
// VisionInspectionWizard: vizbot's fixture binding, as the segmentation plugin
// sees it here.
// ----------------------------------------------------------------------------
// In vizbot a feature follows the part through the fixture transform bound to
// it. In this program the window's ROI Alignment has already done that: every
// tool receives the preprocessed crop of its source ROI, turned back to the
// taught pose when ROI Alignment is on. So the plugin is always told "no
// fixture, identity transform" -- the same answer vizbot gives a program with
// no fixture -- and reads its ROI straight out of the crop.
// ============================================================================

#include "programs_structures.h"
#include "../fixture/FixtureLocator.h"

namespace fixture_binding {

inline FixtureTransform transformOf(const features*)
{
    FixtureTransform t;
    t.matrix = (cv::Mat_<double>(2, 3) << 1, 0, 0, 0, 1, 0);
    return t;
}

inline bool boundFixtureExists(const features*) { return false; }

} // namespace fixture_binding

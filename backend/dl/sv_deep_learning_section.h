#pragma once
// VisionInspectionWizard: vizbot's "Deep learning" catalog heading. Here the
// catalog is the Tools page's own list (category "Deep Learning" in main.cpp),
// so adding a plugin's XML snippet to a heading has nothing to do.
#include <string>

namespace sv_deep_learning_section {
inline const char* key() { return "Deep learning"; }
inline void add(const std::string&) {}
} // namespace sv_deep_learning_section

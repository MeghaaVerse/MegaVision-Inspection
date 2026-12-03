# Run Mode and four additional feature adapters

## What is wired
- Detection page supports **Template Match**, **Color Recognition**, **Edge Count**, **Spot Existence**; numeric and enumerated controls are generated from the exact Label/cParam/dParam information in the supplied headers. Each instance stores its own parameter values in project JSON.
- Run Mode is after Relationships. The Relationships page can be empty; run still works.
- Folder source is the directory containing the imported image. `Run Folder` runs image files in sorted filename order, applying the imported crop mode, window-specific ROI and preprocessing to each enabled detection.
- The Run table contains per-image feature results, checked Line/Circle measurements, and any selected relationship measurements. Witness lines are drawn for relationships that return geometric endpoints. No pass/fail tolerances exist for independent measurements/relationships yet: a finite measurement value is displayed as valid, not as a tolerance-tested PASS.
- `Teach selected reference` teaches reference models for the currently selected window's Template Match and Color Recognition instances from the imported image; models live in memory only.

## Important limitations
The supplied original algorithms are coupled to another program's `programs_structures.h`, feature archive arrays, and callback registration. They are preserved unchanged as `*_original.{h,cpp}.txt` in `backend/additional_algorithms/` but **are not directly compiled**. Instead, this package includes self-contained, separately editable OpenCV adapters:

- `template_match.cpp`: approximate **outer-contour Hu-shape score** using shape matching. It does NOT calculate inner-contour score or implement the full original two-contour training logic. The `Min Inner Score %` and `Inner Search Margin` UI settings are retained but currently not acted on.
- `color_recognition.cpp`: simple single-color HSV reference comparison. It does NOT implement the original 4-template label classifying behavior or category judge and therefore should not be considered algorithm equivalent.
- `edge_count.cpp`: Hough edge-line count. Does NOT reproduce the original polygon-vs-parallel-lines inference or all edge modes. Some original dropdowns are UI-only in this adapter.
- `spot_existence.cpp`: thresholded connected-component spot counting. Does NOT implement separate two-ROI count behavior; uses the feature's selected ROI.

**These are implementation scaffolds, NOT verified reproductions of the supplied originals.** Do not use in production without comparing outputs against the original OSM algorithms and completing the missing logic. Source reference filenames intentionally remain separate for later faithful porting.

Additional limitations: run images display ROI bounding boxes for individual detections, rather than the full per-feature internal overlays; source ROI crop is assumed to have compatible geometry with the saved settings. Geometric preprocessing that moves coordinates is rejected by relationship measurement (not transformed). Teaching models are not serialized to JSON. Run Folder is synchronous in the UI and may temporarily block on large folders. Output is not yet exported to a separate CSV or PASS/FAIL folders.

## Build
Open `CMakeLists.txt` or `VisionInspectionWizard.pro` in Qt Creator with Qt 5.12.3 and OpenCV 4.6.0. This host does not have Qt5/OpenCV development dependencies; the package has been source-checked but not compiled end-to-end.

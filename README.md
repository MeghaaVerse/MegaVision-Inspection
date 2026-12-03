# Vision Inspection Wizard — Line Existence integration

This is the existing six-page Qt Widgets wizard with its original `backend/sv_preprocessing.h` and `.cpp` unchanged, plus a standalone `backend/sv_line_detection.h/.cpp` adapter.

## Build (Ubuntu Qt 5.12 / OpenCV 4.x)

- In Qt Creator: open `VisionInspectionWizard.pro` and build using Desktop Qt 5 kit.
- CLI with qmake: `qmake VisionInspectionWizard.pro && make -j$(nproc)`.
- Or: `cmake -S . -B build && cmake --build build -j$(nproc)`.

## Calibration

1. Create/open project, import image, select an inspection window, create a ROI, preprocess it.
2. On Detection page choose **Existence → Line Existence → Add Selected Feature**.
3. Select that feature from Added Detection Features. Select the base ROI.
4. In the lower-right graphical view drag the green/yellow rectangle, adjust its handles, and drag the red circular handle to rotate.
5. Adjust **Search Direction** and **Intensity Transition** (Black → White / White → Black / Either), **Sensitivity**, **Min Line Rate (%)**, **Search Line Count**, and **Max Fit Error (px)**.
6. The fitted line and OK/NG result are previewed on the processed ROI; save the project JSON to persist the parameters and search rectangle.

## Algorithm notes

- The line search operates **only on the already-preprocessed ROI image**. It does not threshold again or open a manual-click popup.
- Direction is relative to the rotated search rectangle, not the screen. Black/white transition is evaluated along that directed scan.
- Each scanline selects its strongest qualifying transition; a robust line is fit to the resulting points, with outlier distance filtering. **Line rate** is the percentage of scheduled scans that yield inlier points, not raw edge-pixel count.
- The old `sv_vizbot_line_presence_absence.cpp/.h` depends on the separate legacy OSM framework (`programs_structures.h`, XML maps, global template state). It is **not compiled here**; its sensitivity/polarity/line-fitting ideas were adapted into `sv_line_detection.cpp` for this standalone project.
- For pixels already binarized to pure 0/255, choose polarity based on the desired transition from background to part. With rotated ROI, the search direction controls the local scan direction.
- The other detection features remain configuration-only until their own backends are integrated.
- Qt and OpenCV development packages were unavailable in the creation environment, so this deliverable has not been compiled/tested on the target workstation.

# Geometrical Relationships update

Added 7th wizard page, **Relationships**, after Detection.

1. Add at least two enabled Line Existence or Circle Existence detections on the Detection page. Each has its own unique instance ID and ROI.
2. Open Relationships. Select Feature A and Feature B and click **+ Add Pair**.
3. Click the pair in the saved pairs list. Only applicable calculators are displayed: Line+Line, Line+Circle, or Circle+Circle.
4. Tick any number of measurement checkboxes. Selected measurements draw witness lines and labels on the inspection image. Values are listed in the table.
5. Create additional pairs as needed. Each retains independent checkboxes. Save Project serializes pairs in the `relationships` JSON array and Load Project restores them.

### Code organization

`backend/relationships/relationship_common.h` contains shared geometric primitives and segment geometry. `relationship_extras.h` contains shared helper functions. `relationship_registry.h/.cpp` supplies available measurement types. Each of **26 relationship calculators** is implemented in its own `.h`/`.cpp` pair. Both CMake and qmake configurations include them. Original line, circle, preprocessing and individual measurement modules are retained.

### Measurement definitions and caveats

- Line+Line minimum distance is **finite segment to finite segment**, not infinite-line separation. Values are 0 for intersecting segments.
- Line+Line angle is the **acute orientation difference** (0..90 degrees), not signed 0..180 degrees.
- Circle+Circle center-offset magnitude is a 2D image metric, **not** certified GD&T concentricity.
- Circle+Circle signed external clearance = center distance minus sum of radii; negative values indicate external overlap, and nested boundaries require the separate internal clearance metric.
- Nominal annular thickness is defined only for nested circles. The internal clearance metric accounts for center offset.
- Only the selected pair is visualized at once to keep overlays understandable. Every enabled pair is persisted; a later runtime can evaluate them all.
- Measurements are in pixels until a calibrated pixel-to-mm conversion is applied. They do not yet implement per-relation OK/NG tolerance checks.
- Relationships only compare geometries in the **same inspection window**. Cross-camera coordinates require calibration.
- Geometric preprocessing operations (crop, mirror, rotate, affine, perspective) are **not** supported by the relationship preview until inverse coordinate transforms are added. It reports an error rather than showing ungrounded distances.
- Current preview executes both source detectors from their saved settings. No independent cached analysis across pages yet.

### Build

Open the project in Qt Creator via `CMakeLists.txt` or `VisionInspectionWizard.pro`, using Qt 5.12.3+ and OpenCV 4.6.0+. This package was source-reviewed and CMake reached `find_package(Qt5)` but the environment has no Qt5 CMake package, so build / UI verification is pending on the target workstation.

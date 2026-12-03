# Independent measurement modules

- Each module has its own `.h`/`.cpp` in `backend/measurements/`.
- `measurement_registry.cpp` maps modules to the right-hand table; it does not contain the measurement algorithms.
- Line detection and circle detection retain their inlier points (`edge_points`) for measurement modules.
- Table selection is stored per detection instance under `visible_measurements` in project JSON.
- The GUI table **displays information only**. Checking a row does not yet make it a pass/fail inspection condition.
- `N/A` means unavailable or unsupported by the returned data, rather than a manufactured measurement.
- Ovality uses opposite-angle sample pairs, and can be N/A when opposite points are missing.
- Roundness is radial peak-to-valley of observed edge points against the fitted circle, not certified minimum-zone roundness.
- Undulation/waviness and roughness are exploratory image-space estimates using an 11-point moving-average separation; edge points should be uniformly sampled and ordered for metrology use.
- Pixel measurements are in local processed-ROI coordinates; physical scaling and formal measurement tolerances require an additional layer.

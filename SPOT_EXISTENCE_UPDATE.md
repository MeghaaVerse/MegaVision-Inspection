# Spot Existence integration

* Detection → Existence → Spot Existence, with movable/resizable square ROI in Detection preview.
* UI controls from original header: Min Area (200), Max Area (90000), Spot count (10), Exist OK (Yes). Duplicate Thresh Min, Thresh Max and Reverse Range were intentionally removed; these belong to Preprocessing.
* Binary image convention: 0=background, 255=foreground. Use preprocessing threshold polarity as needed.
* The standalone backend `backend/additional_algorithms/spot_existence.h/.cpp` counts 8-connected components in the square area, shows component bounds and area, and returns 1/NG based on count rule. No internal threshold, inversion, grayscale normalization, or morphological opening/closing.
* Original provided code also used morphological OPEN and CLOSE with a 3x3 rectangular kernel, in addition to grayscale conversion, 8-bit normalization, gray-range threshold and optional invert. The wizard already has all these operations. To reproduce old behavior, add them explicitly to its preprocessing pipeline, in the same order; take care not to double-filter components.
* Spot ROI is per detection instance and serialized to JSON. Folder run uses the configured local square ROI.
* Relationships remain optional and only support compatible geometry pairs; Spot Existence does not provide geometry for relationships.

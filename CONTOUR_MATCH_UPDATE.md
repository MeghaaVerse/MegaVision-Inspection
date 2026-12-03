# Contour Match

Detection > Measurement > Contour Match.

Set the rectangular ROI and select the contour rank (largest, second largest,
third largest). Similarity threshold defaults to 85%, following the donor's
argument default (the donor caller did not load the XML slider).

The input is an already-preprocessed 8-bit single-channel binary mask or edge
image. No grayscale conversion, thresholding, Canny or morphology is performed
inside the feature. For the donor edge pipeline use optional Histogram
Equalization, Open/Close with ellipse kernel, Manual Threshold (if desired),
Canny, and Dilate with a 3x3 ellipse. Canny thresholds for Low/Standard/High
sensitivity are 80/220, 60/180, and 40/120; for the stricter Edge method,
multiply these by 1.3. Auto Canny is newly available and uses the donor's
mean-driven thresholds. Do not draw status text onto the binary mask.

Calibration: select the contour on a known good image, click Teach Master
Contour. The master points are stored per feature and saved in JSON.
Run Mode: extract the selected test contour, PCA-align its major axis,
try 180-degree ambiguity, normalize scale by contour area, compare Hu
moments using matchShapes I1, calculate 100*exp(-4*distance), and halve
the score if normalized area/perimeter ratio is outside 0.8–1.2.
Compare that score to the configured threshold for OK/NG.

The donor's rank fallback selects the smallest available valid contour
when fewer contours than the desired rank are available. Contours <=5
square pixels are discarded. Run mode never teaches a new master.
Changing the ROI or contour rank clears the stored master; re-teach after
any preprocessing changes. The score is intended for shape similarity,
not absolute dimensional tolerance (scale is normalized).

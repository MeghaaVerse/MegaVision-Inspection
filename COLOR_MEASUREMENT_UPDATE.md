# Color Measurement

Add Measurement → Color Measurement. Move and resize the orange ROI onto a
surface. No training or reference image is required. Choose RGB, HSV or HSI,
one channel and one statistic; set the inclusive minimum/maximum limits.
Inside Range passes inside the limits; Outside Range passes outside them.
Reversed limits are swapped as in the donor code.

All 12 channel statistics appear in Available Info / Measurements. Tick any
to include them in Run Mode. The primary output is the measured numerical
value, not a boolean score. HSI S/I use 0–1, HSV H uses 0–179, HSI H uses
degrees, and remaining RGB/HSV channels use 0–255. Hue statistics use the
donor's ordinary linear arithmetic, so avoid patches straddling red's
hue wraparound. Results include every pixel in the ROI, including background.

The project JSON saves the ROI, parameters and selected measurements.
Colour-space conversion is intrinsic to measurement; no extra preprocessing
is added.

# Color Contrast

Add Measurement → Color Contrast in Features after configuring the inspection
window and preprocessing. Both rectangular ROIs are independent graphics items:

- Orange: detection area, evaluated on each frame.
- Pink: reference colour, taught from a good master.
- Use Edit ROI to bring either rectangle to the front when they overlap.
- Click inside to drag, select first and drag square handles to resize.
- Teach Reference Colour after positioning both ROIs. The master score is
  captured from the detection ROI against the reference ROI on that frame.
- Set minimum and maximum score manually. Either whole-region matching or
  small-patch comparison uses the same inclusive score range.
- Changing either ROI, feature type or brightness requires re-teaching.

The original HSV histogram/correlation method is retained. The score is the raw
correlation mapped to 0–100 and rounded to two decimals for both display and
decision. No sensitivity bonus applies. NG still reports the measured score.
Brightness must be enabled for monochrome input.
No threshold, blur or morphology is added in this feature.

Project JSON stores both rectangle coordinates and a lossless PNG of the taught
reference patch, master score and range independently for every feature instance.
Older projects need re-teaching; their effective former minimum is migrated
and maximum defaults to 100. Run mode never
re-teaches the master. The input is the existing preprocessed inspection image.

Build via the existing qmake or CMake project using Qt 5 and OpenCV 4.

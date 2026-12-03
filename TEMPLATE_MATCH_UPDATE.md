# Template Match

Detection > Measurement > Template Match.

1. Import a known-good master image. In Preprocessing, configure the same
   pipeline that will be applied to production images. The final image must
   be 8-bit single-channel grayscale (binary is also accepted).
2. Select a source ROI, add Template Match, and move/resize/rotate its box
   over a distinctive feature. Set Alignment tolerance (0–64 px, default 12).
3. Click Teach Master Template. The upright patch is learned and compared
   against the calibration image; the self-match score is displayed.
4. Set Score Min/Max (default 70–100). Save the project.
5. Run Folder compares each input to the saved master; it never teaches from
   a test frame. The score is 0–100 and determines OK/NG.

Each instance retains its own template PNG embedded in the project JSON,
rotatable ROI, processed image resolution, margin and score limits. Moving,
resizing or rotating the teach box clears that instance's master. Re-teach
after changing preprocessing or the source image geometry.

The supplied OSM wrapper relies on TemplateMatchTool and FixtureLocator,
whose implementations are not included in the donor files. This standalone
adapter uses OpenCV normalized correlation (TM_CCOEFF_NORMED) clamped to
0–100, searching only within the local alignment tolerance along the taught
box axes. ROI extraction rotates the patch upright; this is geometric sampling,
not thresholding or other preprocessing. Flat templates are rejected.
No fixture transform or global part search is implemented; large translation
or rotation beyond the taught pose will require a separate fixture feature.
This is not a claim of numerical equivalence to the unavailable donor tool.

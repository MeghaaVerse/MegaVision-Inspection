#pragma once
// ============================================================================
// FixtureLocator - general-purpose "find where the part moved to" helper.
// ----------------------------------------------------------------------------
// PURPOSE
//   Any measurement/inspection tool (line-to-line angle, point-to-line
//   distance, circle diameter, existence checks, OCR region-finding, etc.)
//   needs to know: "the user drew this ROI/point/line on the BASE image --
//   where is the equivalent location in THIS test image, given the part may
//   have shifted, rotated, or moved?"
//
//   FixtureLocator answers that question once per test image. Call
//   learn() one time on your base/reference image + the region that
//   identifies the part. Then, for every test image, call locate() to get
//   a FixtureTransform, and use FixtureLocator::transformPoint() /
//   transformPoints() / transformRect() to carry your base-image-relative
//   ROIs, points, and lines into that test image's coordinate system.
//
// HOW IT WORKS (two-stage, most-precise-first)
//   1. AKAZE keypoint matching + RANSAC-estimated similarity transform.
//      Fast and precise whenever the part has enough visual texture/detail
//      (text, engravings, surface marks, edges with corners, etc.) --
//      recovers rotation, uniform scale, and translation together, and
//      doesn't need to already know the rotation in advance.
//   2. Falls back to contour/shape-based matching (silhouette shape +
//      area-based scale + angle-search-based rotation + centroid-based
//      translation) for plain, low-texture parts where AKAZE can't find
//      enough reliable keypoints.
//
//   Both stages report which method succeeded and a confidence score, so
//   callers/logs can see which path was used.
//
// WHAT THIS DOES NOT DO (yet)
//   This is the foundation only, exactly as scoped: it does not implement
//   any measurement algorithm (lines, circles, distances, angles, OCR).
//   Those are separate tools that CALL this to get their working coordinate
//   system, then do their own detection within it.
// ============================================================================

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

// The transform mapping BASE IMAGE coordinates -> TEST IMAGE coordinates,
// as computed by FixtureLocator::locate(). Use FixtureLocator's static
// transform*() helpers to apply it -- don't reach into `matrix` directly
// unless you specifically need to.
// A single learned edge-direction sample for the GRADIENT method (see
// FixtureLocator::Params::gradient_use_fallback for the full rationale).
// Public (file scope, like FixtureTransform) rather than nested/private,
// since the free functions that build/subsample these in
// fixture_locator.cpp need to name the type.
struct GradientModelPoint
{
    cv::Point2f pos;  // centered on ref_contour_center_, base-image pixel units
    cv::Point2f dir;  // unit gradient direction at this point
};

struct FixtureTransform
{
    bool found = false;

    double angle_deg = 0.0;     // rotation from base -> test, degrees
    double scale = 1.0;         // uniform scale from base -> test
    double confidence = 0.0;    // 0-100, meaning depends on method_used
    std::string method_used;    // "AKAZE", "CONTOUR", or "" if not found

    cv::Mat matrix;             // 2x3 CV_64F affine matrix, base -> test coords
};

class FixtureLocator
{
public:
    struct Params
    {
        // ---- AKAZE stage (tried first) ----
        double akaze_threshold = 0.0008;     // lower = more keypoints, slower
        float  akaze_ratio_test = 0.75f;     // Lowe's ratio test threshold
        int    akaze_min_inliers = 8;        // minimum RANSAC inliers to accept
        double akaze_min_inlier_ratio = 0.35;// minimum inlier fraction to accept
        // PERF: OpenCV's AKAZE defaults (4 octaves x 4 layers = 16-step
        // scale pyramid) are built for detecting features across a huge
        // scale range. A fixture-mounted camera doesn't need that -- scale
        // is already bounded by min_scale/max_scale below (0.5x-2x here),
        // i.e. at most a ~3-octave range -- so extra octaves just cost
        // pyramid-construction time for scale steps that can never occur.
        // Trimmed to 3 octaves (still covers the full 0.5x-2x bound with
        // margin) -- one of two changes (the other is the search-ROI crop
        // in MainWindow) that bring per-frame AKAZE cost down substantially
        // with no measured change in match confidence on the validated
        // dataset.
        // pyramid depth reduced to 3 octaves originally; tightened further
        // to 2 -- your min_scale/max_scale bound (0.5x-2x) is exactly a
        // factor-of-4 range, which 2 octaves already covers with no
        // margin lost (1 octave = 1 factor-of-2 scale step), so this is
        // the floor for that setting without narrowing your actual
        // accepted scale range.
        // TESTED against real images spanning a full 360deg rotation range
        // (the glue-bottle fixture -- richly labeled, scale stays ~0.99-
        // 1.00 across frames, no real size variation between captures).
        // Swept 2 -> 1: identical 7/8 real-image success rate, ~17-19%
        // faster (32.8ms -> 26.5-27.3ms avg in sandbox across multiple
        // pad_mult values), and confidence actually IMPROVED on every
        // successful frame (e.g. 51% -> 63%, 40.5% -> 55.6%) -- fewer
        // scale-space octaves means less spurious/noisy candidate matches
        // diluting the correlation for a part that doesn't need multi-
        // octave scale coverage in the first place. Different lever from
        // Session 31's octave_layers change (which caused a real
        // regression) -- octaves controls how many DISTINCT scale levels
        // get built, octave_layers controls how finely each one is
        // subdivided; reducing the former is safe here specifically
        // because this fixture's real scale variation is near zero, not
        // because "fewer scale steps is generally fine" -- a fixture with
        // real scale variation between captures could regress the same
        // way octave_layers did. Validated against the full regression
        // suite (not just this one fixture's data) before shipping.
        int    akaze_octaves = 1;            // default 4; lower = faster, less scale range
        // REAL REGRESSION FOUND from production data: 3 looked safe against
        // an 8-image reconstructed test (Session 31), but your actual
        // production log showed two DIFFERENT real frames that used to
        // succeed at the default of 4 now failing entirely at 3 (both
        // AKAZE and the CONTOUR fallback failing, costing 132-136ms --
        // MORE than the 87-101ms these frames cost when they succeeded
        // before). A full failure is worse than the modest per-frame
        // speed this bought. Reverted to 4. The reconstructed test that
        // looked clean had already shown one discrepancy (a frame that
        // failed there despite succeeding in real production) -- that
        // should have been weighted as a fragility warning rather than a
        // reconstruction-fidelity footnote; this is the actual lesson
        // from that miss.
        int    akaze_octave_layers = 4;       // default 4; lower = faster, coarser scale steps
        // PERF: AKAZE's dominant cost is building its nonlinear diffusion
        // pyramid, which scales with PIXEL AREA, not keypoint count --
        // confirmed on-device: match (which does scale with keypoint
        // count) was already cheap (~200ms) while detect (the pyramid)
        // was 1.4-1.6s over a ~2 megapixel search region, and raising the
        // threshold barely moved that detect number. So the pyramid
        // itself is what has to shrink. Detects on a downscaled copy of
        // the search region/ROI, then immediately rescales the resulting
        // keypoint coordinates back up into full-resolution image space
        // before anything downstream (matching, RANSAC, the final
        // transform) touches them -- so every other stage still operates
        // in true full-resolution coordinates and needs no changes. This
        // costs a bit of keypoint localization precision (roughly
        // 1/akaze_detect_scale px), which is fine here: this transform
        // only has to place each tool's ROI onto the part -- every tool
        // (caliper edges, circle scan) does its own sub-pixel refinement
        // within that ROI afterward, so it doesn't need pixel-perfect
        // input. 1.0 = off (full-res detection, original behavior).
        // Tightened 0.5 -> 0.35 for a further ~2x pixel-area cut (0.35^2
        // vs 0.5^2), chasing sub-100ms. If match confidence or inlier
        // count starts looking marginal in the [FIXTURE_TIMING_DEBUG] /
        // conf=NN readout on your real dataset, back this up toward 0.5 --
        // there's a real floor past which too few keypoints survive to
        // reliably clear akaze_min_inliers. Tightened once more, 0.35 ->
        // 0.28, for the last stretch to sub-100ms on the current tight
        // search area -- with refKps=258/testKps~580 and conf staying
        // high at 0.35, there was clear headroom before hitting the
        // inlier floor. Re-check conf= after this change; back off toward
        // 0.35 if it drops noticeably.
        double akaze_detect_scale = 0.28;

        // ---- Coarse-to-fine (only kicks in for LARGE search areas -- see
        // note on locate() below) ----
        // This is the "multi-scale" lever: a single detect pass at
        // akaze_detect_scale already shrinks pixel area a lot, but its
        // cost still scales with the FULL search area you hand it. That's
        // fine when the search area is already tight (a stable
        // fixture-mounted caliper tool barely needs any search margin).
        // It stops being fine once a tool needs a wide margin or "search
        // whole image" (OCR/recognition/existence tools, where the part
        // can land almost anywhere) -- there, a single pass over that
        // whole huge area is expensive even downscaled.
        // The fix: two passes instead of one. Pass 1 is CHEAP because
        // it's both low-detail (akaze_coarse_prescale, much smaller than
        // akaze_detect_scale) AND run over the full (large) search area --
        // just enough to get a rough "it's approximately here." Pass 2 is
        // full-detail (normal akaze_detect_scale) but runs over a SMALL
        // crop around that rough location, so it's cheap too. Two cheap
        // passes beat one expensive one, but only when the search area is
        // genuinely much bigger than the part -- the actual gate for this
        // is in locate() itself (anticipated refine-crop area vs 50% of
        // the search region), NOT akaze_coarse_to_fine_area_ratio below --
        // that parameter is currently dead code (declared, saved/loaded
        // with fixture files, never actually read in the decision path).
        // Left as a known, minor cleanup item rather than fixed here,
        // since it doesn't affect current behavior -- flagging so it
        // isn't mistaken for the real control.
        //
        // REAL PRODUCTION FINDING (Session 34-35): for a fixture whose
        // learned part occupies a large fraction of its search region,
        // this two-pass split can be NET WORSE than a single pass, not
        // just less beneficial -- confirmed directly: on the glue-bottle
        // fixture, the split showed a 25-44% fallback rate (refine
        // misses, falls back to the full slow path anyway, costing MORE
        // than the split was meant to save) and was the actual root
        // cause of one specific frame failing completely across several
        // sessions in a row. Raising akaze_coarse_to_fine_pad_mult (see
        // below) to a value that correctly trips the 50%-threshold guard
        // -- causing this fixture to skip the split and always use the
        // single, full-precision pass -- fixed BOTH problems: 0% fallback
        // rate, 0 failures (the previously-failing frame now succeeds
        // cleanly), and a tighter, more predictable per-frame time
        // (74-96ms vs the split's own wider, spikier range). This isn't
        // a fallback being "settled for" -- it measured better on every
        // axis for this fixture. The split still exists and still helps
        // fixtures whose ROI is genuinely small relative to their search
        // region (unchanged, still the design intent) -- this is fixture-
        // specific behavior via the ratio of ROI size to search region,
        // not a global verdict on coarse-to-fine itself.
        bool   akaze_coarse_to_fine = true;
        double akaze_coarse_to_fine_area_ratio = 4.0; // search area must be > this x the learned part's own area to trigger
        // REAL BUG FOUND from production data: at 0.15, the coarse pass's
        // own keypoint count/match precision was too degraded to clear its
        // own inlier requirements -- it was failing on EVERY frame, for
        // this fixture, silently. That means locateCoarseToFine() bailed
        // out immediately every time (see its own `if (!coarse.found)
        // return result` at the very top), and the caller fell all the way
        // back to a full single-pass AKAZE detect over the ENTIRE search
        // region -- the coarse-to-fine speedup was never actually
        // engaging, despite being fully built and switched on. Confirmed
        // directly with a dedicated debug print: `coarse pass: found=0`
        // on every single frame at 0.15; raising to 0.20 made it
        // `found=1` and the refine pass then genuinely shrank to a small
        // crop around the found position (confirmed: searchRegion 3813x2048
        // -> refine crop 1562x852). Total AKAZE detect time dropped from
        // 340-508ms to ~59ms in the same test -- not a tuning nudge, a
        // real different-mechanism-actually-running result.
        //
        // This direction (less aggressive downscale, not more) should be
        // safe as a general default -- it can only preserve MORE keypoint
        // precision, never less, so it should make the coarse pass more
        // likely to succeed on other fixtures too, not less; the only
        // cost is a modest pass-1 time increase (still far cheaper than
        // never engaging coarse-to-fine at all). Validated against the
        // existing regression suite before shipping, but this needs
        // confirming on real hardware across more than one fixture before
        // fully trusting it as universal.
        double akaze_coarse_prescale = 0.20;          // pass 1: aggressive downscale, just needs a rough fix
        // At 1.5, the anticipated refine-crop area often ends up LARGER
        // than the full search region itself for fixtures with a sizeable
        // learned ROI (measured directly: 2.4x larger for one real
        // fixture), which trips the caller's own "only bother if this
        // will actually be smaller" guard in locate() and skips
        // coarse-to-fine entirely -- see that guard's own comment.
        // Session 25 lowered this to 0.5. Session 34 raised it to 0.7 to
        // reduce a fallback-rate problem seen in production. Session 35:
        // your real hardware log confirmed this went further than
        // expected -- 0.7 pushes the anticipated refine-crop area past
        // locate()'s own 50%-of-search-region guard for this fixture's
        // dimensions, so coarse-to-fine now correctly skips entirely and
        // every frame uses the single, full-precision pass instead. That
        // turned out to be the better outcome, not just an accepted
        // side effect: 0% fallback rate (was 25-44%), 0 failures
        // (previously one frame failed consistently across sessions --
        // now succeeds), and tighter per-frame timing (74-96ms vs the
        // split's own wider, spikier range including one 178ms failure
        // spike). See the akaze_coarse_to_fine comment above for the
        // full finding. Kept at 0.7 -- this is now doing exactly what's
        // wanted for this fixture, confirmed on real hardware, not
        // theorized.
        double akaze_coarse_to_fine_pad_mult = 0.7;   // pass 2 crop padding, in units of the learned ROI's own width/height

        // ---- Contour stage (fallback) ----
        int    contour_angle_coarse_step = 8;  // degrees, first pass
        int    contour_angle_fine_range = 8;   // +/- degrees around coarse best
        int    contour_angle_fine_step = 1;    // degrees, refinement pass
        double contour_min_match_score = 40.0; // 0-100, minimum to accept

        // NEW LEVER, more robust than just tightening contour_angle_coarse_step:
        // a mounted fixture usually has a real, physically-limited
        // rotational tolerance -- the part doesn't arrive at ANY angle.
        // Restricting the search to that real tolerance doesn't just
        // reduce discretization error like a tighter coarse step does, it
        // ELIMINATES a distant competing basin from consideration
        // entirely. Confirmed necessary via real hardware testing: a
        // bottle-shaped part (long body, tapered neck) still had 1/5
        // frames land on the wrong side of a ~180deg-apart competing
        // angle even with a tightened coarse step -- restricting the
        // search range removes that competing basin outright rather than
        // just making it less likely to win. Same convention as
        // patch_angle_search_range_deg: 180.0 (default) = full 360deg
        // search, unchanged for every existing fixture. Narrow this to
        // the fixture's actual known rotational tolerance once you know
        // it -- too tight will make CONTOUR silently MISS a genuinely
        // more-rotated part rather than misreport it, so verify against
        // real production variance first.
        double contour_angle_search_range_deg = 180.0;

        // CONTOUR-ONLY PERF (no AKAZE code touched by this or any of the
        // params below): the old angle search rotated the whole candidate
        // CROP image per candidate angle (warpAffine + matchTemplate),
        // which is what made CONTOUR cost seconds on smooth/low-texture
        // parts. Chamfer angle search instead computes one
        // distance-transform of a small region around the candidate PER
        // FRAME (not per angle), then per angle only rotates the learned
        // contour's own (much smaller) point set and sums
        // distance-transform lookups at those points -- O(#points) per
        // angle instead of O(#crop pixels) per angle. Same coarse-then-fine
        // sweep as before, just computed against points instead of warped
        // images. Default ON; set false to fall back to the original
        // image-warp angle search (kept intact) for direct comparison.
        bool   contour_use_chamfer_angle_search = true;
        // Distance (px) beyond which a template point is considered "not
        // on an edge at all" for scoring purposes -- caps how much a
        // single badly-placed point can hurt the score, and sets the scale
        // for converting avg distance into a 0-1 goodness score
        // (score = 1 - avgDist/this, clamped). Tune up if genuine matches
        // score low despite looking visually aligned; down if wrong-angle
        // false positives score too high.
        double contour_chamfer_max_dist_px = 20.0;
        // Learned contour points are resampled to exactly this many,
        // evenly spaced BY ARC LENGTH around the perimeter (not by raw
        // point index -- CHAIN_APPROX_SIMPLE emits far more points per
        // unit length on curved sections than straight ones, so
        // index-based sampling can under-represent or entirely miss a
        // small localized feature; arc-length sampling avoids that).
        // 800 is cheap even on a Pi -- chamfer's whole point is that this
        // cost no longer scales with image pixels.
        int    contour_chamfer_sample_points = 800;

        // CURVATURE-WEIGHTED resampling on top of the arc-length-uniform
        // base above -- found necessary via real hardware testing: a
        // bottle-shaped part (long straight body + a tapered neck at ONE
        // end only) was flipping between two ~180deg-apart candidate
        // angles frame to frame, because the ONLY thing distinguishing
        // "neck this way" from "neck the other way" -- the taper -- is a
        // small, gradual feature whose contribution to the averaged
        // chamfer score was being diluted by hundreds of sample points
        // along the long, perfectly-symmetric-looking straight body.
        // Weighting sample density toward high-curvature regions (the
        // taper, corners, notches) and away from long straight runs
        // (which look identical whether "flipped" or not, so contribute
        // no real discriminating signal) directly amplifies the weak
        // asymmetric signal relative to the diluting one -- same total
        // point budget (contour_chamfer_sample_points), no runtime cost
        // change, just redistributed to where they actually help.
        // 0.0 = pure arc-length-uniform (old behavior, unchanged).
        // Higher = more aggressively concentrated on high-curvature
        // points. 2.0 is a reasonable starting point; increase if a
        // part's discriminating feature is very subtle relative to a
        // long featureless run, decrease if over-concentrating on noise-
        // driven curvature spikes on an otherwise smooth boundary.
        double contour_curvature_weight = 2.0;

        // ROTATIONAL SYMMETRY GUARD: CONTOUR matches against the outer
        // silhouette shape, which is blind to any rotationally-symmetric
        // part (hex heads, squares, anything with N-fold symmetry) --
        // confirmed on real hardware: a hex bolt head scored ~98%
        // "confidence" while CONTOUR had silently locked onto a rotation
        // 60deg off the true one, because a hexagon genuinely looks
        // near-identical every 60deg and the stamped marking that
        // actually breaks that symmetry is a small fraction of the total
        // contour. learn() checks the reference contour against ITSELF
        // under rotation; if any angle outside a small window around 0
        // scores nearly as well as the true (0deg) match, the shape is
        // flagged as rotationally ambiguous and CONTOUR refuses to run
        // for that fixture at locate() time (reports not-found) rather
        // than hand back a confident wrong answer -- AKAZE (which uses
        // actual surface texture/marks, not just the silhouette) remains
        // unaffected and is the right tool for exactly this case.
        double symmetry_detection_exclude_deg = 30.0;  // window around 0 considered "the true match", not a competing symmetry
        // CALIBRATED against real hardware, not just synthetic shapes:
        // 0.97 (the original value) was tuned against a mathematically
        // PERFECT synthetic hexagon (competing ratio 0.9996) and missed a
        // REAL hex bolt head, which -- being an actual manufactured,
        // photographed, thresholded object rather than a crisp polygon --
        // scored somewhere under 0.97 and slipped through unflagged
        // (confirmed: the exact CONTOUR-locks-onto-wrong-angle symptom
        // persisted on real hardware after the guard shipped). Lowered to
        // 0.93, which still sits safely above the notched-ring test
        // shape's own natural competing-angle ratio (0.9195, measured
        // directly) so a genuinely asymmetric part doesn't get
        // false-flagged, while catching real-world imperfect symmetry
        // that a too-strict bar would miss.
        double symmetry_detection_threshold = 0.93;    // an outside-window angle scoring >= this FRACTION of the true (0deg) score flags the shape as symmetric
        // Operator opt-in for a part that really IS rotationally symmetric
        // (a plain ring, a round disc): CONTOUR still runs, but only its
        // POSITION is used -- the rotation is fixed at 0deg, because the
        // silhouette cannot tell the angle and a guessed one would spin the
        // ROIs. Off by default: the guard above stays exactly as it was.
        bool contour_allow_symmetric = false;

        // ---- PATCH stage (fallback after AKAZE and CONTOUR) ----
        // Multi-scale/rotation normalized-cross-correlation template match
        // against the learned reference's own binary crop (the same
        // ref_orientation_crop_ CONTOUR's old image-warp search used --
        // reused here, no new learn-time UI/ROI needed). Ported from a
        // separate hybrid contour+patch+AKAZE tool that was confirmed
        // working on exactly the two part types that broke both AKAZE
        // (low/no texture) and CONTOUR (low image contrast so Otsu can't
        // cleanly segment the part, or a learn ROI that doesn't match what
        // findContours isolates as a standalone shape): NCC template
        // matching cares about the feature's actual pixel pattern, not a
        // clean silhouette or strong local keypoints, so it tolerates both
        // failure modes. Cached rotated/scaled template variants are built
        // once at learn()/load() time (buildPatchVariants()), matching the
        // pattern already used for chamfer's arc-length point cache.
        // DEFAULT DISABLED (confirmed unsafe on real hardware): PATCH's
        // template is built from ref_orientation_crop_, which is Otsu-
        // binarized -- the SAME binarization CONTOUR already depends on.
        // On a genuinely low-contrast part where Otsu can't cleanly
        // segment the part from the background, PATCH doesn't get the
        // "tolerates low contrast" benefit it was added for -- it matches
        // Otsu's already-broken output, which produced a confident (82%)
        // WRONG match against blank background space on real production
        // images, at 36-43 SECONDS per frame besides. Left implemented
        // (not reverted) since the underlying NCC/pyramid machinery is
        // sound -- proven correct on the marked-hexagon case, which had
        // clean, well-separated binary content -- but do not enable this
        // for a real fixture until the low-contrast case is fixed
        // properly (e.g. matching raw grayscale instead of a Otsu-binary
        // crop, or an adaptive/manual threshold override), not just
        // re-tested and hoped-for.
        bool   patch_use_fallback = false;
        int    patch_coarse_angle_step = 15;   // degrees, first pass -- matches the reference tool's tuned default
        // NEW LEVER, not yet used by any real fixture: the coarse pass
        // previously ALWAYS swept the full 0-360deg regardless of what the
        // fixture actually needs. A mounted production fixture is usually
        // mechanically constrained -- the part doesn't arrive at any
        // random angle, just within some real tolerance. Restricting this
        // to that real tolerance directly cuts the number of coarse
        // variants (and therefore total PATCH time) proportionally, with
        // zero algorithm risk -- it's just not doing unnecessary work.
        // 180.0 (default) = full 360deg search, today's behavior,
        // unchanged for every fixture that doesn't explicitly narrow this.
        // Set to e.g. 30.0 for a fixture where the part is known to never
        // arrive more than +/-30deg from the learned orientation.
        double patch_angle_search_range_deg = 180.0;
        double patch_scale_min = 0.80;
        double patch_scale_max = 1.20;
        double patch_coarse_scale_step = 0.10;
        double patch_fine_angle_range = 10.0;  // +/- degrees around coarse best
        double patch_fine_angle_step = 2.0;
        double patch_fine_scale_range = 0.05;  // +/- around coarse best scale
        double patch_fine_scale_step = 0.025;
        // 0-100: minimum NCC score (as a percentage) to accept a PATCH
        // match. NCC's own scale is roughly comparable to CONTOUR's
        // combinedScore/AKAZE's confidence but not identical -- start at
        // the reference tool's own default (30 -> scaled to 30.0 here)
        // and tune against your real parts.
        double patch_min_match_score = 30.0;
        // PYRAMID ROUGH PASS: the reference tool's own profiling found the
        // coarse full-resolution scan across ~120 rotated/scaled variants
        // was, by far, the dominant cost (confirmed independently here:
        // without this, a 1600x1600 test frame took 16-17 SECONDS). The
        // coarse pass runs against a pyramid_scale-downsized copy of both
        // the search region and every cached variant instead -- same
        // variants tried, same winner found (correlation peaks survive
        // downsampling essentially unchanged for shapes this size), just
        // computed over ~1/4 the pixels at 0.5 scale. Only the FINE
        // refinement pass (small crop around the rough winner) runs at
        // full resolution, so final precision is unaffected.
        bool   patch_use_pyramid = true;
        double patch_pyramid_scale = 0.5;   // 0.5 = faster, 0.25 = much faster but rougher (matches reference tool's own tuning)

        // GRAYSCALE + CLAHE, not Otsu-binary: ROOT-CAUSE FIX for a bug
        // found on real hardware -- PATCH originally matched against
        // ref_orientation_crop_ (Otsu-binarized), the SAME binarization
        // CONTOUR already depends on. On a part where Otsu can't cleanly
        // segment foreground from background (low contrast), that meant
        // PATCH's template was garbage before matching even started --
        // confirmed directly: it returned an 82%-confidence match against
        // blank background space on a real low-contrast part. PATCH now
        // matches CLAHE-contrast-enhanced GRAYSCALE content directly,
        // never touching a binary threshold, so genuinely subtle contrast
        // that Otsu would collapse to noise still has real, correlatable
        // pixel structure. CLAHE (contrast-limited adaptive histogram
        // equalization) rather than plain global equalization because it
        // normalizes contrast in local neighborhoods, which is what
        // recovers detail in a narrow dark intensity band without
        // blowing out noise elsewhere in the frame.
        double patch_clahe_clip_limit = 3.0;
        int    patch_clahe_tile_size = 8;

        // MANUAL THRESHOLD OVERRIDE for CONTOUR's binarization -- found
        // missing by directly comparing against a reference tool's own
        // thresholdByParam() (and confirmed by its own UI having an
        // explicit "Threshold Mode: Manual / Auto" toggle): CONTOUR here
        // previously had ONLY automatic per-frame Otsu
        // (otsuWithAutoInvert()), no manual option at all. Auto-Otsu
        // recomputes its cut point fresh from each frame's own histogram,
        // which can shift meaningfully frame-to-frame on a part with
        // reflective/variable surface finish -- confirmed on real
        // hardware: CONTOUR's chamfer score was uniformly ~0.07-0.09
        // across an entire batch, consistent with "never finds a stable
        // silhouette" rather than "ambiguous between two candidates". A
        // manually-tuned FIXED threshold, set once for the real lighting
        // setup, doesn't have that instability.
        // 0 (default) = automatic Otsu, today's behavior, unchanged for
        // every existing fixture. Nonzero = fixed threshold at
        // abs(value); positive = THRESH_BINARY (foreground brighter than
        // cut point), negative = THRESH_BINARY_INV (foreground darker) --
        // same sign convention as the reference tool's own
        // object_thresh_val, so any tuning notes from testing there
        // transfer directly.
        int    contour_threshold_val = 0;

        // REAL CAUSE FOUND from a genuinely reflective real part (a
        // polished metal ring): specular highlights on the object reach
        // brightness levels ABOVE the entire background (confirmed
        // directly: highlight pixels at 255 vs background max of 121),
        // so a single-sided threshold correctly marks the object's dark
        // regions as foreground but leaves holes wherever a highlight
        // lands. At the default 3x3 morphological close, this shattered
        // one real ring's silhouette into 901 disconnected fragments --
        // explains why CONTOUR was failing outright (found=false) on
        // this part, not just picking a wrong orientation. Swept kernel
        // size directly against the real image: 3->516 fragments,
        // 9->121, 15->28 (largest fragment's bbox stays correctly on the
        // ring), 21->13 BUT at 21 the largest fragment's bbox becomes the
        // ENTIRE image -- the kernel is now large enough to bridge the
        // gap to the frame's own dark border, a real regression. Full
        // 14-image real-data validation: kernel=3 gave 7/14 correct
        // finds, kernel=9 gave 14/14 (94-100% confidence throughout).
        // 9 is the tested safe ceiling for this specific part; kept
        // configurable rather than hardcoding a value tuned for one
        // fixture, since a normal non-reflective part has no reason to
        // pay the extra cost of a larger kernel.
        int    contour_morph_close_kernel_size = 3;

        // ---- Gradient stage (new 4th method, tried between AKAZE and
        // CONTOUR) -- sparse edge-direction correspondence, PatMax/HALCON-
        // style. Unlike CONTOUR (which only sees WHERE the silhouette
        // boundary is), this also uses which WAY each boundary point's
        // gradient points, so a small one-sided asymmetric feature (e.g. a
        // taper) actively penalizes the wrong-side rotation hypothesis
        // instead of just failing to reward the right one -- this is what
        // actually addresses the neck/base-confusion class of bug on a
        // mostly-symmetric elongated shape, not a tuning workaround for it.
        // Also doesn't depend on AKAZE's keypoints (uses every above-
        // threshold edge pixel, not just corners) or on CONTOUR's clean
        // Otsu-thresholded silhouette (uses raw gradient direction from the
        // same CLAHE-enhanced grayscale PATCH already builds, so it
        // degrades gracefully on the same low-contrast parts that break
        // Otsu instead of failing outright).
        //
        // DELIBERATELY FEW KNOBS, BY REQUEST: everything geometry-dependent
        // (edge magnitude threshold, point spacing/count, angle
        // quantization step) is computed automatically per-fixture from the
        // learn ROI in buildGradientModel() -- not exposed as a Params
        // field at all -- so this method needs close to zero per-fixture
        // tuning, the same way AKAZE already does. Only the two knobs below
        // exist, same convention as contour_angle_search_range_deg /
        // contour_min_match_score.
        // OFF BY DEFAULT, same convention as patch_use_fallback --
        // real-testing found this is NOT yet a safe default-on
        // replacement for CONTOUR/PATCH (see CHANGES.md): enabling it
        // unconditionally regressed the existing marked-hexagon symmetry
        // case and a couple of other validation tests where CONTOUR/PATCH
        // were already correct. Opt this in per-fixture once validated
        // against that fixture's own real images, the same discipline
        // PATCH itself already follows.
        bool   gradient_use_fallback = false;
        // 180.0 = full 360deg search (default, safe for an unknown/new
        // fixture); narrow once the real mechanical rotational tolerance is
        // known, same convention as contour_angle_search_range_deg /
        // patch_angle_search_range_deg.
        double gradient_angle_search_range_deg = 180.0;
        // 0-100: minimum directional-correlation score to accept a
        // GRADIENT match. Score is the average cosine similarity between
        // each model point's learned gradient direction and the test
        // image's gradient direction at the matched pose, rescaled to
        // 0-100 -- NOT directly comparable to CONTOUR's combinedScore or
        // PATCH's NCC score numerically, tune against your own real data.
        // 65.0, not the round-number 35.0 CONTOUR/PATCH default to:
        // measured directly on the bottle-shape ambiguity test (see
        // gradient_bottle_180deg_test.cpp) -- correct matches scored
        // 0.93-1.0, but the two hardest near-boundary rotations (closest
        // to the 0deg/180deg symmetry axis) landed on the WRONG side with
        // scores around 0.59-0.61. 65.0 cleanly separates the two
        // populations on that synthetic dataset with a small margin, but
        // this needs the same real-hardware re-verification every
        // synthetic threshold in this project has needed before being
        // trusted (see contour_threshold_val's own history) -- do not
        // assume this transfers untested to your real part.
        double gradient_min_match_score = 65.0;

        // ---- Shared sanity bounds (reject absurd results either method) ----
        double min_scale = 0.5;
        double max_scale = 2.0;

        // EXPERIMENTAL, OFF BY DEFAULT -- tested directly against real
        // production data and found NOT reliably effective (see
        // CHANGES.md): on a genuine ~50/50 neck-vs-base ambiguity across
        // 28 real frames, this shuffled which frames flip (13/15 ->
        // 15/13) rather than resolving it, and flipped some previously-
        // correct results to wrong ones. Left in, disabled, in case a
        // tighter Fixture ROI (concentrating more of the point budget on
        // the actual distinguishing feature) makes the underlying
        // direction signal strong enough for this to actually help --
        // re-test with CONTOUR_TIEBREAK_DEBUG=1 before ever enabling this
        // by default for a real fixture.
        bool contour_direction_tiebreak_enabled = false;
    };

    FixtureLocator() = default;
    explicit FixtureLocator(const Params& p) : params_(p) {}

    // Learn the fixture from a base/reference image, using `roi` as the
    // region that identifies "the part" (or a distinctive sub-region of
    // it). roi is in baseImage pixel coordinates. Builds BOTH the AKAZE
    // and contour reference data in one pass, so locate() can try either.
    bool learn(const cv::Mat& baseImage, const cv::Rect& roi);

    // Locate the learned fixture in a new image. `searchRoi` optionally
    // restricts the search area (test-image coordinates); pass a
    // default-constructed cv::Rect() to search the whole image (the
    // general-purpose default -- matches "work in any extent/context").
    FixtureTransform locate(const cv::Mat& testImage, const cv::Rect& searchRoi = cv::Rect()) const;

    // VisionInspectionWizard: run ONE method ("AKAZE", "CONTOUR", "GRADIENT"
    // or "PATCH") on its own, without the others or the method memory. For
    // the teach report: locate() stops at the first method that works, and
    // on the teach image that is always AKAZE, so it never shows whether the
    // fallbacks can find the part. GRADIENT / PATCH still report not found
    // when their fallback is switched off.
    FixtureTransform locateWith(const std::string& method, const cv::Mat& testImage,
                                const cv::Rect& searchRoi = cv::Rect()) const;
    // True when the taught outline is rotationally symmetric and "Symmetric
    // part" is off, so CONTOUR refuses to run for this fixture.
    bool contourDisabledAsSymmetric() const;
    // VisionInspectionWizard: the black/white picture CONTOUR learns from --
    // the same threshold (auto Otsu with polarity, or the signed override) and
    // morphological close learn() applies -- for the live fixture preview.
    static cv::Mat contourBinary(const cv::Mat& roiGray, int thresholdVal, int morphKernel);

    // ---- Coordinate transfer: carry base-image-relative geometry into a
    // located test image ----
    static cv::Point2f transformPoint(const FixtureTransform& t, const cv::Point2f& basePt);
    static std::vector<cv::Point2f> transformPoints(const FixtureTransform& t, const std::vector<cv::Point2f>& basePts);
    // Transforms an axis-aligned base-image rect into a (possibly rotated)
    // test-image rect -- use this for tool "Detection Area" ROIs that were
    // drawn axis-aligned in the base image.
    static cv::RotatedRect transformRect(const FixtureTransform& t, const cv::Rect& baseRect);

    // Same, but for a base ROI that was ALREADY drawn at an angle in the
    // base image (e.g. a caliper-style line search box, whose long axis
    // must point along the expected edge direction). Combines the ROI's
    // own base-image angle with the fixture's detected rotation, so the
    // result correctly points along the expected direction regardless of
    // how the part has rotated. Use this one for anything caliper-based;
    // transformRect() above would silently lose the ROI's own angle.
    static cv::RotatedRect transformRotatedRect(const FixtureTransform& t, const cv::RotatedRect& baseRect);


    // Builds the 180deg-rotated ALTERNATIVE to a found transform -- same
    // real-world position and scale, angle flipped by 180deg about the
    // same pivot. Added specifically to let a downstream tool (e.g.
    // TemplateMatchTool, scored against a small distinguishing feature
    // like a notch) disambiguate a genuine ~180deg orientation ambiguity
    // that CONTOUR's own silhouette-only matching cannot resolve on a
    // near-symmetric part -- see TUNING_GUIDE.md's notch/thread part
    // history for the full rationale. Returns an unfound transform if `t`
    // itself wasn't found.
    FixtureTransform flipTransform180(const FixtureTransform& t) const;

    // Resets the adaptive-method-memory optimization (last_successful_
    // method_) back to unset, so the NEXT locate() call re-tries the full
    // method order from scratch (AKAZE first) instead of trusting
    // whichever method is currently remembered. For callers with a
    // downstream correctness signal locate() itself can't see (e.g.
    // Template Matching's own score, after orientation resolution) --
    // if that signal says the remembered method's last result was
    // actually wrong despite reporting found=true, call this so the
    // system gets a chance to self-correct on the next frame rather than
    // staying silently locked onto a method that keeps guessing wrong.
    // See last_successful_method_'s own comment for the full finding
    // this addresses. Safe to call every frame if desired -- it only
    // clears a hint, not the underlying transform or fixture memory.
    void invalidateMethodMemory() const { last_successful_method_.clear(); akaze_has_worked_ = false; }

    // ---- Persistence (so a fixture learned once on a desktop can be
    // reused without re-learning, same pattern as the circlip project) ----
    bool save(const std::string& path) const;
    bool load(const std::string& path);

    bool isLearned() const { return learned_; }
    const Params& params() const { return params_; }
    void setParams(const Params& p) { params_ = p; }
    const Params& getParams() const { return params_; }
    // Re-derives cached data (chamfer points, symmetry guard, patch
    // variants, gradient model) from whatever's already loaded, using the
    // CURRENT params_ -- for testing a new contour_curvature_weight (etc.)
    // against an already-loaded fixture without needing the original base
    // image to re-run a full learn(). setParams() alone does NOT do this;
    // it only replaces the struct.
    void refreshDerivedData() { rebuildChamferPoints(); detectRotationalSymmetry(); buildPatchVariants(); buildGradientModel(); }

private:
    Params params_;
    bool learned_ = false;

    // AKAZE reference data (keypoints stored in BASE-IMAGE coordinates,
    // i.e. already offset by the learn-time ROI, so matches map directly)
    std::vector<cv::KeyPoint> akaze_keypoints_;
    cv::Mat akaze_descriptors_;

    // Contour fallback reference data
    std::vector<cv::Point> ref_contour_;      // base-image coordinates
    double ref_contour_area_ = 0.0;
    cv::Point2f ref_contour_center_{0.0f, 0.0f};
    cv::Mat ref_orientation_crop_;            // binary crop used for angle search
    cv::Rect ref_roi_;

    // Subsampled (arc-length-uniform), centered reference contour points
    // used by the chamfer angle search: point = original - ref_contour_center_,
    // so at locate() time each point only needs rotate(angle)*scale +
    // translate(centerFull) to land in the candidate's frame -- no image
    // warp needed. Built once in learn()/load(), not per-frame.
    std::vector<cv::Point2f> ref_contour_pts_centered_;

    // Set by detectRotationalSymmetry() (called from learn()) when the
    // reference contour's own silhouette is ambiguous under rotation --
    // see the Params comment on symmetry_detection_exclude_deg for why
    // this exists. When true, locateContour() refuses to run for this
    // fixture rather than returning a confidently wrong angle.
    bool ref_contour_rotationally_symmetric_ = false;

    // ADAPTIVE METHOD MEMORY: which method (AKAZE vs CONTOUR) last
    // actually succeeded for THIS fixture. Confirmed on real hardware
    // (multiple batches, smooth-surface parts): a fixture where AKAZE
    // reliably fails still paid for the full AKAZE attempt (coarse-to-fine
    // pass included) on EVERY frame before falling through to CONTOUR --
    // 150-500ms wasted per frame, dwarfing CONTOUR's own ~30-130ms. Once
    // CONTOUR is known to be the fixture's actual working method,
    // locate() tries it FIRST on later frames and skips AKAZE entirely.
    // Mutable because locate() is const; "" = no preference yet.
    // Safety: if CONTOUR ever fails on some frame despite being
    // remembered (bad frame, lighting, occlusion), locate() falls through
    // to the full normal order (coarse-to-fine AKAZE, single-pass AKAZE,
    // then CONTOUR) before conceding, so a bad frame can never get
    // permanently stuck skipping a method that might have worked.
    // NOTE: for a fixture flagged ref_contour_rotationally_symmetric_,
    // CONTOUR can never succeed, so this can never become "CONTOUR" and
    // the skip below is simply inert for that fixture -- confirmed by
    // tracing every call site (kept in, at the person's request, after
    // that was explained: it's not what's limiting AKAZE's hit rate on a
    // symmetric-shape fixture, but it's still doing real work on
    // fixtures where CONTOUR is a legitimate, un-guarded fallback).
    //
    // REAL GAP FOUND from production data: the "can never get
    // permanently stuck" claim above is only true when CONTOUR FAILS a
    // frame. It says nothing about CONTOUR SUCCEEDING with the WRONG
    // answer -- and for a part with a near-180deg-symmetric silhouette
    // (confirmed on a real ring/eyebolt-shaped part), CONTOUR reporting
    // found=true is not evidence it found the CORRECT orientation, only
    // that it found A plausible-shaped, plausible-sized blob. One single
    // transient AKAZE miss (motion blur, a bad live-capture frame) is
    // enough to set this to "CONTOUR", after which the early-exit path
    // in locate() trusts CONTOUR's own found=true and never gives AKAZE
    // another chance -- permanently, for the rest of the session, even
    // though CONTOUR keeps landing on the wrong orientation every time
    // and a downstream Template Match score would show exactly that.
    // locate() itself has no visibility into Template Matching (that
    // lives in the caller, mainwindow.cpp) -- so the fix is a feedback
    // hook the caller can use: see invalidateMethodMemory() below.
    mutable std::string last_successful_method_;
    // Set once AKAZE has located this fixture on any frame. After that the
    // method memory never skips AKAZE: a frame where AKAZE misses must not
    // hand every later frame to CONTOUR/GRADIENT, which on a part whose
    // outline is symmetric (a hex bolt head) report "found" at a wrong angle.
    mutable bool akaze_has_worked_ = false;

    // Cached rotated/scaled variants of ref_orientation_crop_, built once
    // at learn()/load() time by buildPatchVariants() -- same caching
    // pattern as ref_contour_pts_centered_, just for PATCH's NCC template
    // match instead of CONTOUR's chamfer point match. Not persisted (cheap
    // to rebuild from ref_orientation_crop_, which IS persisted).
    struct PatchVariant { cv::Mat patch; double angle = 0.0; double scale = 1.0;
        // Offset, in this patch's OWN local pixel coords, from the patch's
        // (0,0) to the point that corresponds to ref_contour_center_ (the
        // same absolute-base-image pivot CONTOUR/AKAZE both use). Needed
        // because cropToNonZero() after each rotate+scale shifts where
        // local (0,0) actually is, differently per variant -- without
        // tracking this, the matched patch's bounding-box center would be
        // used as the pivot instead, which is a DIFFERENT point than
        // ref_contour_center_ whenever the crop isn't perfectly centered
        // on the contour's centroid, silently misplacing every downstream
        // ROI transform (transformRect/transformRotatedRect) even when
        // the match itself is correct.
        cv::Point2f centerOffset = cv::Point2f(0, 0);
    };
    std::vector<PatchVariant> cached_patch_variants_;
    // Pyramid-scale-downsized copies of cached_patch_variants_, built once
    // at learn()/load() time alongside the full-res set -- see the Params
    // comment on patch_use_pyramid for why. centerOffset here is already
    // scaled to match (i.e. in the DOWNSIZED patch's own local coords).
    std::vector<PatchVariant> cached_patch_variants_pyramid_;

    // ROOT-CAUSE FIX for the Otsu-dependency bug: a CLAHE-contrast-enhanced
    // GRAYSCALE crop of the learn ROI, entirely separate from
    // ref_orientation_crop_ (which stays Otsu-binary, used only by
    // CONTOUR/the old image-warp search -- zero shared state, so this
    // change cannot affect AKAZE or CONTOUR's behavior at all). PATCH now
    // builds its variants from THIS, and matches against a similarly
    // CLAHE-enhanced grayscale search region -- never touching a binary
    // threshold -- so a part where Otsu can't cleanly segment foreground
    // from background (confirmed on real hardware: this is exactly what
    // made the old binary-based PATCH match blank background space with
    // false confidence) still has real, correlatable pixel content to
    // match against. Built once at learn()/load() time by
    // buildGrayPatchVariants().
    cv::Mat ref_gray_crop_;

    // GRADIENT reference data (PatMax/HALCON-style sparse edge-direction
    // model) -- see the Params comment on gradient_use_fallback for the
    // full rationale. Built once in learn()/load() by buildGradientModel()
    // from ref_gray_crop_ (same CLAHE-enhanced grayscale PATCH already
    // builds -- zero shared state with AKAZE/CONTOUR's own reference data,
    // same isolation discipline as every method added before this one).
    // Points are centered on ref_contour_center_ (the same shared pivot
    // every method uses), each storing position + unit gradient direction.
    // "_coarse_" is a much smaller, wider-spaced subset used for the first
    // (cheap, downsampled) search pass; the full set is used only for the
    // final small-window local refinement. Not persisted -- cheap to
    // rebuild from ref_gray_crop_, which IS persisted, same pattern as
    // cached_patch_variants_.
    std::vector<GradientModelPoint> ref_gradient_points_;
    std::vector<GradientModelPoint> ref_gradient_points_coarse_;

    // Set by detectGradientRotationalSymmetry() (called at the end of
    // buildGradientModel()), same role as ref_contour_rotationally_symmetric_
    // for CONTOUR -- refuses to run locateGradient() for a fixture whose
    // reference shape is genuinely ambiguous under rotation (e.g. a hex
    // head) rather than hand back a confident wrong answer. Expected to
    // trigger far less often than CONTOUR's guard for an asymmetric-but-
    // subtle part (see the Params comment for why direction-aware scoring
    // separates true-vs-competing angles better), but the safety net stays
    // in for genuinely symmetric shapes.
    bool ref_gradient_rotationally_symmetric_ = false;

    // Builds ref_gradient_points_ / ref_gradient_points_coarse_ from
    // ref_gray_crop_, and calls detectGradientRotationalSymmetry(). Called
    // at the end of learn() (after buildPatchVariants(), since it depends
    // on ref_gray_crop_ which that builds) and again at the end of load().
    void buildGradientModel();
    // Self-similarity check for the gradient model, same purpose/pattern as
    // detectRotationalSymmetry() but direction-aware (position AND gradient
    // direction must both match at a competing angle to count against the
    // fixture, not just position) -- see the member comment above.
    void detectGradientRotationalSymmetry();

    // Rebuilds ref_contour_pts_centered_ from ref_contour_ / ref_contour_center_
    // (arc-length-uniform resampling). Called at the end of learn(), and
    // again at the end of load() since the cache itself isn't persisted.
    void rebuildChamferPoints();

    // Checks the reference contour against itself under rotation; sets
    // ref_contour_rotationally_symmetric_ if the shape is ambiguous. See
    // the Params comment on symmetry_detection_exclude_deg. Called at the
    // end of learn()/load(), same as rebuildChamferPoints() (also not
    // persisted -- cheap to recompute).
    void detectRotationalSymmetry();

    // Builds cached_patch_variants_ from ref_orientation_crop_ (rotate +
    // scale, coarse_angle_step / coarse_scale_step spacing). Called at the
    // end of learn()/load(), same pattern as the two functions above.
    void buildPatchVariants();

    FixtureTransform locateAkaze(const cv::Mat& testGray, const cv::Rect& searchRoi, double scaleOverride = -1.0) const;
    // GRADIENT: sparse edge-direction correspondence against
    // ref_gradient_points_/_coarse_. Tried after AKAZE, before CONTOUR --
    // see the Params comment on gradient_use_fallback for why.
    FixtureTransform locateGradient(const cv::Mat& testGray, const cv::Rect& searchRoi) const;
public:
    // Debug-only: score the learned GRADIENT model at an EXPLICIT
    // candidate (center, angle) against an arbitrary test image, bypassing
    // the pyramid search entirely. Added specifically to isolate a real
    // bug found against Rohit's production images (same-image self-match
    // scoring far below 1.0) -- lets a known-correct pose be scored
    // directly to tell "the search landed in the wrong place" apart from
    // "the scoring function itself is wrong even at the right place".
    double debugGradientScoreAt(const cv::Mat& testGray, cv::Point2f centerLocal, double angleDeg) const;
    // Same as above but replicates a specific PYRAMID LEVEL's exact
    // conditions (downsample scale, blur kernel, coarse vs fine point
    // set) -- added to compare the coarse level's TRUE-pose score against
    // whatever wrong peak the coarse search actually picked, to tell
    // "the coarse level's signal is too weak to find" apart from
    // "the coarse level found a stronger wrong peak elsewhere".
    double debugGradientScoreAtLevel(const cv::Mat& testGray, cv::Point2f centerFullRes, double angleDeg,
                                      double scale, int blurKernel, bool useCoarseSet) const;
    cv::Point2f debugRefContourCenter() const { return ref_contour_center_; }
    cv::Rect debugRefRoi() const { return ref_roi_; }
    bool debugRefContourEmpty() const { return ref_contour_.empty(); }
    bool debugRefOrientationCropEmpty() const { return ref_orientation_crop_.empty(); }
    bool debugRefContourSymmetric() const { return ref_contour_rotationally_symmetric_; }
    int debugRefContourPointCount() const { return (int)ref_contour_.size(); }
    // Added for VizBot's teach-time self check: AKAZE is often the only method
    // available (CONTOUR disables itself on a symmetric silhouette, and the
    // GRADIENT/PATCH fallbacks are off by default), so the reference keypoint
    // count is the single most useful number for explaining a failed locate.
    int debugRefKeypointCount() const { return (int)akaze_keypoints_.size(); }
    double debugRefContourArea() const { return ref_contour_area_; }

    // Live fragment-count diagnostic for threshold tuning -- this is the
    // pending item from the original handoff (validation_tools/README.md):
    // manually picking contour_threshold_val previously required
    // eyeballing brightness, which the project's own history shows is
    // unreliable (a -40 value that looked plausible produced 1385
    // fragmented pieces instead of ~1, only caught by counting fragments
    // directly against the real pipeline output). This exposes that same
    // count as a queryable result instead of requiring a rebuild+manual-
    // print cycle each time -- reuses the EXACT thresholding/morphology
    // pipeline locateContour() uses, not a reimplementation, so the count
    // is guaranteed to match what a real locate() call would actually see.
    struct FragmentCountResult
    {
        int totalFragments = 0;      // all contours after threshold+morphology
        int significantFragments = 0; // above a small noise-area floor (>=200px)
        int inRangeCandidates = 0;    // pass the same area-ratio gate locateContour() uses
        double largestArea = 0.0;
        double thresholdApplied = 0.0; // the actual cut value used (Otsu's own pick if thresholdOverrideVal==0)
    };
    FragmentCountResult countContourFragments(const cv::Mat& testImage, const cv::Rect& searchRoi,
                                               int thresholdOverrideVal) const;

    // Live segmentation-preview overlay -- the other pending ask: "when
    // I'm changing the threshold value, an overlay should appear on the
    // image so I know which feature it's picking up", matching the
    // green-highlight preview a reference tool shows. Renders a COPY of
    // `image` (unmodified original still visible underneath) with:
    //   - every foreground pixel at this threshold tinted translucent
    //     green, inside `roi` -- this is the direct answer to "what is
    //     the threshold actually grabbing"
    //   - the single largest candidate contour outlined in yellow
    //   - that contour's centroid marked, with a short cyan arrow toward
    //     its farthest boundary point -- a cheap, fast stand-in for "which
    //     end does the algorithm consider distinctive", useful for
    //     eyeballing a suspected orientation flip before running a full
    //     Test Run
    // Pure visualization -- does not call learn() or touch any fixture
    // state, safe to call on every threshold spinbox tick.
    static cv::Mat renderSegmentationPreview(const cv::Mat& image, const cv::Rect& roi, int thresholdVal);
private:
    FixtureTransform locateContour(const cv::Mat& testGray, const cv::Rect& searchRoi) const;
    // Does the real work; `allowFastPath` gates the coarse-to-fine
    // findContours() localization. locateContour() itself is a thin
    // wrapper that always retries with allowFastPath=false if the fast
    // attempt comes back not-found -- see its own comment for why this
    // is the right level to guarantee correctness at.
    FixtureTransform locateContourCore(const cv::Mat& testGray, const cv::Rect& searchRoi, bool allowFastPath) const;
    // PATCH: multi-scale/rotation NCC template match against
    // cached_patch_variants_. Fallback after AKAZE and CONTOUR both fail
    // (or CONTOUR is disabled by the rotational symmetry guard) -- see the
    // Params comment on patch_use_fallback for why this exists.
    FixtureTransform locatePatch(const cv::Mat& testGray, const cv::Rect& searchRoi) const;
    // Multi-scale (pyramid) search: cheap wide-area rough pass, then a
    // precise pass over a small crop around that rough result. Returns
    // not-found if either pass fails, so the caller can fall back to the
    // normal single-pass search over the full original area.
    FixtureTransform locateCoarseToFine(const cv::Mat& testImage, const cv::Rect& sRoi) const;
};

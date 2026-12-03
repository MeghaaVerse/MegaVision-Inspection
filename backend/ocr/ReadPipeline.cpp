#include "ReadPipeline.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>

namespace readpipe {

const char *modeName(Mode m)
{
    switch (m) {
    case Mode::Bypass:         return "bypass (operator ROI is the text)";
    case Mode::FixtureBounded: return "fixture-bounded region";
    case Mode::Detector:       return "detector proposes boxes";
    }
    return "?";
}

const char *readerName(Reader r)
{
    switch (r) {
    case Reader::Line:   return "LINE";
    case Reader::Char:   return "CHAR";
    case Reader::Hybrid: return "HYBRID";
    }
    return "?";
}

const char *rowPolicyName(RowPolicy p)
{
    switch (p) {
    case RowPolicy::BestMatch: return "best match to the expected string";
    case RowPolicy::Sharpest:  return "sharpest";
    case RowPolicy::Tallest:   return "tallest";
    case RowPolicy::MostInk:   return "most ink";
    case RowPolicy::AllRows:   return "all rows";
    }
    return "?";
}

std::string Timing::summary() const
{
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "detect %.0f  group %.0f  recognise %.0f  align %.0f  "
                  "evidence %.0f  segment %.0f  classify %.0f  TOTAL %.0f ms  "
                  "(%d read%s)",
                  detectMs, groupMs, recogniseMs, alignMs, evidenceMs,
                  segmentMs, classifyMs, totalMs,
                  recognitions, recognitions == 1 ? "" : "s");
    return buf;
}

namespace {

using Clock = std::chrono::steady_clock;
double msSince(const Clock::time_point &t)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

/*
 * One definition of ink for the whole path: LineGrouper's, whose kernel comes
 * from the marking's stroke width rather than from the region's shape. The
 * local copy this replaced scaled its kernel to the region, which on a short
 * detector box destroyed the strokes it was meant to find.
 */
cv::Mat greyOf(const cv::Mat &m)
{
    if (m.channels() == 3) { cv::Mat g; cv::cvtColor(m, g, cv::COLOR_BGR2GRAY); return g; }
    if (m.channels() == 4) { cv::Mat g; cv::cvtColor(m, g, cv::COLOR_BGRA2GRAY); return g; }
    return m;
}

} // namespace

/* VisionInspectionWizard: region `i` of a multi-region engine result, as a
 * one-region result -- every per-region vector sliced to that region. */
static OcrRawResult oneRegion(const OcrRawResult &all, int i)
{
    OcrRawResult one;
    const auto pick = [i](const auto &from, auto &to) {
        if (i >= 0 && size_t(i) < from.size()) to.push_back(from[size_t(i)]);
    };
    pick(all.boxes, one.boxes);
    pick(all.texts, one.texts);
    pick(all.scores, one.scores);
    pick(all.charScores, one.charScores);
    pick(all.charSpans, one.charSpans);
    pick(all.charRunnerUp, one.charRunnerUp);
    pick(all.charRunnerUpScores, one.charRunnerUpScores);
    pick(all.logits, one.logits);
    pick(all.logitsT, one.logitsT);
    pick(all.logitsC, one.logitsC);
    pick(all.charTimesteps, one.charTimesteps);
    one.logitsAreProbabilities = all.logitsAreProbabilities;
    return one;
}

Result run(OcrEngineBase &engine,
           const cv::Mat &frame,
           const cv::Rect &roiIn,
           const std::vector<std::string> &references,
           const Params &p)
{
    const auto tAll = Clock::now();
    Result r;
    if (frame.empty()) {
        r.reason = verify::Reason::NoText;
        r.detail = "no frame";
        return r;
    }

    const cv::Rect full(0, 0, frame.cols, frame.rows);
    /* What the size guards measure against: the frame the region came from
     * where the caller said, otherwise what we were handed. */
    const double frameArea = p.sourceFrameArea > 0 ? p.sourceFrameArea
                                                   : double(full.area());
    const cv::Rect roi = (roiIn.width > 0 && roiIn.height > 0) ? (roiIn & full) : full;
    if (roi.width < 16 || roi.height < 8) {
        r.reason = verify::Reason::NoText;
        r.detail = "the region is too small to hold a line of text";
        return r;
    }

    /*
     * CHAR and HYBRID need this recipe's own classifier, and with none they
     * REFUSE rather than quietly reading the line instead.
     *
     * An operator who selected character-by-character verification and was
     * silently given line reading would believe they had a check they do not
     * have, and would have no way to find out. Falling back is the most
     * dangerous thing this function could do, so it is the one thing it will
     * not do.
     */
    if (p.reader != Reader::Line && (!p.classifier || !p.classifier->trained())) {
        r.reason = verify::Reason::NotCalibrated;
        r.detail = std::string(readerName(p.reader))
                 + " reading classifies each character against this recipe's font "
                   "library, and this recipe has no trained classifier. Teach the "
                   "characters first, or select LINE reading -- this will not fall "
                   "back to line reading on its own, because you would not be told.";
        r.timing.totalMs = msSince(tAll);
        return r;
    }

    /*
     * ── 0. is the RECIPE usable at all? ───────────────────────────────────
     *
     * Both checks below are properties of the reference list, not of the
     * picture, so they run first and cost nothing. Detection is 0.9-2.8 s on
     * this hardware; spending it and then refusing on something that was
     * decidable before the camera was read is just a slower way to say no.
     *
     * They are also deliberately independent of what any row happened to
     * read: a recipe fault that only surfaced when a particular part went past
     * would refuse on Tuesday and pass on Wednesday.
     */
    const std::vector<std::string> &charList = engine.charList();
    std::vector<std::vector<int>> expected;
    {
        /*
         * A reference containing a character the recogniser has no class for
         * cannot be verified AT ALL -- not "verified with lower confidence".
         * The aligner would silently skip that position, every other character
         * would line up, and the part would pass on a string nobody checked.
         *
         * So it refuses, and names the characters. This is a recipe fault and
         * the operator has to be told which character to remove or which model
         * to load, not left with a verdict that quietly covers fewer positions
         * than the string has.
         */
        std::string allUnmapped;
        for (const std::string &ref : references) {
            std::string unmapped;
            expected.push_back(ctc::expectedClasses(ref, charList, &unmapped));
            for (char u : unmapped)
                if (allUnmapped.find(u) == std::string::npos) allUnmapped += u;
        }
        /*
         * TWO ACCEPTED STRINGS THAT NO IMAGE CAN TELL APART.
         *
         * A reference is verified as a sequence of CLASSES, and the mapping
         * drops whitespace -- so "AB 14" and "AB14" are the same sequence and
         * no picture of any part can distinguish them. An operator who listed
         * both has written a list that cannot identify the part.
         *
         * Checked HERE, against the reference list alone, rather than against
         * what some row happened to read. It is a property of the recipe, not
         * of the frame: testing it per row would make it depend on which part
         * went past, so the same recipe would refuse on Tuesday and pass on
         * Wednesday. It also costs nothing and runs before any image work.
         */
        for (size_t i = 0; i < expected.size(); ++i)
            for (size_t j = i + 1; j < expected.size(); ++j) {
                if (expected[i].empty() || expected[i] != expected[j]) continue;
                r.reason = verify::Reason::AmbiguousReference;
                r.detail = "the accepted strings \"" + references[i] + "\" and \""
                         + references[j] + "\" are the same sequence of characters "
                           "once spacing is removed, so no image can tell them apart "
                           "and a match cannot say which part this is. Remove one, or "
                           "distinguish them with the format mask.";
                r.timing.totalMs = msSince(tAll);
                return r;
            }

        if (!allUnmapped.empty()) {
            r.reason = verify::Reason::UnmappableReference;
            r.detail = "the expected string contains character(s) the recogniser has "
                       "no class for and so cannot verify: \"" + allUnmapped
                     + "\". Remove them from the reference, or load a recogniser whose "
                       "dictionary covers them. Verifying the rest and passing the "
                       "part would be checking fewer characters than the string has.";
            r.timing.totalMs = msSince(tAll);
            return r;
        }
    }


    // ── 1. where does the region to read come from? ───────────────────────
    struct Box { cv::Rect rect; int index; };
    std::vector<Box> boxes;
    /* VisionInspectionWizard: the detector pass's full result (detection AND
     * recognition, the one pass vizbot's released `ocr` feature reads from),
     * kept so a detector box can be read from it -- see the read loop. */
    OcrRawResult detRaw;

    if (p.mode != Mode::Detector) {
        /*
         * The caller already knows where the marking is, so there is nothing to
         * detect. The ROI becomes the one box, and the whole detection cost --
         * about 1.8 seconds a frame on this hardware -- disappears.
         */
        boxes.push_back({ roi, 0 });
    } else {
    const auto tDet = Clock::now();
    const cv::Mat region = frame(roi).clone();
    detRaw = engine.runOCR(region);
    const OcrRawResult &det = detRaw;
    r.timing.detectMs = msSince(tDet);
    if (r.timing.detectMs > p.maxTotalMs) {
        r.reason = verify::Reason::Timeout;
        r.detail = cv::format("detection alone took %.0f ms, past the %.0f ms cap",
                              r.timing.detectMs, p.maxTotalMs);
        r.timing.totalMs = msSince(tAll);
        return r;
    }

    if (det.count() == 0) {
        r.reason = verify::Reason::NoText;
        /*
         * The remedy, not just the diagnosis.
         *
         * The commonest cause on this project's parts is a marking of ONE
         * character: the detector is trained on text and a lone glyph is not
         * text to it, so it returns nothing however the thresholds are set.
         * That is not a tuning problem and the operator must not be sent to
         * hunt for a threshold -- it is a run-mode problem with a one-click
         * answer.
         */
        r.detail = "the text detector found nothing in this region. If the marking is "
                   "a SINGLE CHARACTER, this detector will never find it -- a lone "
                   "glyph is not text to it, at any threshold. Draw the box round the "
                   "character and set the run mode to BYPASS, which hands your box "
                   "straight to reading. Otherwise the region may be the wrong place, "
                   "or the marking too faint for the detector's pixel threshold.";
        r.timing.totalMs = msSince(tAll);
        return r;
    }

    /*
     * The detector's boxes, in FRAME coordinates. It worked on a crop, so every
     * point it returns is offset by the region's origin -- the first thing that
     * crosses this boundary and the easiest to get wrong.
     */
    for (int i = 0; i < int(det.boxes.size()); ++i) {
        if (det.boxes[i].size() < 4) continue;
        std::vector<cv::Point> q;
        for (const auto &pt : det.boxes[i]) q.push_back(cv::Point(pt) + roi.tl());
        boxes.push_back({ cv::boundingRect(q) & full, i });
    }
    if (boxes.empty()) {
        /*
         * The detector found nothing. On a single-character marking that is
         * what it always does -- measured on three such frames, it proposed no
         * box at all -- and the operator needs to be told what to do about it
         * rather than shown an empty result.
         */
        r.reason = verify::Reason::NoText;
        r.detail = "the detector returned no usable box. A marking of ONE "
                   "character is not detected by this detector at all: draw an "
                   "ROI around it and use the bypass mode, which reads the "
                   "region directly.";
        r.timing.totalMs = msSince(tAll);
        return r;
    }
    }   // end of the detector branch

    /*
     * A recipe that expects ONE character.
     *
     * Then the region IS the row, and line grouping has nothing to contribute.
     * Worse than nothing: grouping a single glyph finds structure inside the
     * letter rather than the letter, and on a real part it offered two "rows"
     * 21 and 22 pixels tall out of a 226x190 region. One of those won on
     * sharpness and the character path then read a slice of an A.
     *
     * Decided from the recipe rather than from the image, so it cannot change
     * with the part that happens to go past -- the same reason the ambiguous
     * reference check is made against the reference list.
     */
    const bool oneCharacterExpected =
        !references.empty() &&
        std::all_of(references.begin(), references.end(),
                    [](const std::string &s) {
                        std::string t;
                        for (char c : s) if (!std::isspace((unsigned char)c)) t += c;
                        return t.size() == 1;
                    });

    // ── 2. inside each box, find the lines ────────────────────────────────
    /* detIndex (VisionInspectionWizard): >= 0 when this line IS a detector box,
     * naming its region in detRaw so it is read from the detector pass. */
    struct Line { int boxIndex; cv::Rect inFrame; double charHeight; int detIndex = -1; };
    std::vector<Line> lines;

    for (size_t b = 0; b < boxes.size(); ++b) {
        BoxReport br;
        br.rect = boxes[b].rect;
        br.frameFraction = double(br.rect.area()) / frameArea;

        if (br.rect.width < 12 || br.rect.height < 6) {
            br.grouperWhy = "box too small to examine";
            r.boxes.push_back(br);
            continue;
        }

        /*
         * Refuse an oversized box BEFORE binarising it, not after.
         *
         * The grouper has this guard too, but by the time it runs the caller
         * has already turned the whole box into ink -- and on a box covering
         * the frame that cost 750 ms to produce something that was then thrown
         * away. A refusal should cost almost nothing, so it is checked here,
         * where it is still free.
         */
        if (br.frameFraction > p.group.maxFrameFraction) {
            br.refusedByGuard = true;
            br.grouperWhy = cv::format("%.0f%% of the frame; refused before "
                                       "binarising (limit %.0f%%)",
                                       br.frameFraction * 100,
                                       p.group.maxFrameFraction * 100);
            r.boxes.push_back(br);
            continue;
        }

        if (msSince(tAll) > p.maxTotalMs) {
            r.reason = verify::Reason::Timeout;
            r.detail = cv::format("stopped after %.0f ms while grouping; the hard "
                                  "cap is %.0f ms", msSince(tAll), p.maxTotalMs);
            r.timing.totalMs = msSince(tAll);
            return r;
        }

        linegroup::Params gp = p.group;
        gp.frameArea = frameArea;                    // so the guard can judge

        /*
         * Only the DETECTOR path gets the text-band prior. A detector box is a
         * box round one line of text, so its height measures the text; an
         * operator's ROI is loose by definition and its height measures
         * nothing. Telling the grouper which it is holding is the difference
         * between dropping fragment-sized scale candidates and refusing every
         * correct one.
         */
        /*
         * The region's height is handed over in EVERY mode, because
         * region-relative scale candidates are safe everywhere. Only the
         * detector path claims the region is tight on the text, which is what
         * licenses dropping the fragment-sized candidates as well.
         */
        gp.bandHeightPx = br.rect.height;
        if (p.mode == Mode::Detector) gp.regionIsTextBand = true;

        const auto tG = Clock::now();
        const linegroup::Result g =
            linegroup::group(linegroup::inkOf(greyOf(frame(br.rect))), gp);
        br.groupMs = msSince(tG);
        r.timing.groupMs += br.groupMs;

        if (oneCharacterExpected && !br.refusedByGuard) {
            /* The region is the character. Nothing grouping found competes. */
            br.linesFound = 1;
            br.charHeightPx = g.ok && g.medianHeightPx > 0 ? g.medianHeightPx
                                                           : double(br.rect.height);
            r.boxes.push_back(br);
            lines.push_back({ int(b), br.rect, br.charHeightPx });
            continue;
        }
        if (!g.ok) {
            br.grouperWhy = std::string(linegroup::whyName(g.why)) + ": " + g.detail;
            br.refusedByGuard = (g.why == linegroup::Why::RegionTooLarge);
            r.boxes.push_back(br);
            /*
             * Grouping found no line -- but in bypass and fixture modes the
             * operator has already said this box IS the marking, so there is
             * still something to read. This is the case that matters most: a
             * single character is exactly what grouping cannot find, and it is
             * the case the tool's own advice sends an operator to bypass for.
             * Refusing here left that advice pointing at a mode that could not
             * work either.
             *
             * Not for a guard refusal: a region the size of a frame was turned
             * away for a reason, and reading it anyway would spend the seconds
             * the guard exists to save.
             */
            /* VisionInspectionWizard: in DETECTOR mode too -- the detector has
             * said this box is text, and on stamped OUTLINE characters the ink
             * grouper cannot assemble them while the box itself reads cleanly. */
            if (!br.refusedByGuard)
                lines.push_back({ int(b), br.rect, double(br.rect.height),
                                  p.mode == Mode::Detector ? boxes[b].index : -1 });
            continue;
        }
        br.linesFound   = int(g.lines.size());
        br.charHeightPx = g.medianHeightPx;
        r.boxes.push_back(br);

        for (const linegroup::Line &L : g.lines)
            lines.push_back({ int(b), L.box + br.rect.tl(), g.medianHeightPx });

        /*
         * THE WHOLE BOX, as a line in its own right.
         *
         * In bypass and fixture modes the operator has already said where the
         * marking is -- that is what the mode means -- so the box itself is a
         * legitimate reading of "one line". Grouping is still run, because a
         * loose box round a real row of text wants its row found tightly, but
         * its answer is no longer the only one on offer.
         *
         * Without this a marking of ONE character was unreadable. Grouping a
         * single glyph finds structure inside the letter rather than the
         * letter -- on a real part it returned three "rows", the chosen one a
         * 99x24 strip of a 226x190 region -- and the character path then
         * compared that strip against a taught glyph that was the whole
         * region. The same image, taught and then run, matched itself at 0.28.
         *
         * Adding a candidate cannot make a worse reading win: selection is by
         * the longest reading, so this is chosen only when it explains more of
         * the region than every grouped line did. That is the same argument
         * LineGrouper makes for its own region-scale candidates.
         *
         * VisionInspectionWizard: offered in DETECTOR mode as well, where the
         * box is the detector's own box round a line of text. On a stamped
         * part (hollow OUTLINE characters, "A 654 140 64 04") grouping found
         * only a 155x10 strip of two scratch marks, which read nothing, while
         * the detector's 838x126 box read the row at 0.94 -- and detector mode
         * never tried the box, so the tool reported NOTHING_READ.
         */
        lines.push_back({ int(b), br.rect, g.medianHeightPx > 0
                                                   ? g.medianHeightPx
                                                   : double(br.rect.height),
                          p.mode == Mode::Detector ? boxes[b].index : -1 });

    }

    if (lines.empty()) {
        /*
         * WHY no line, not just THAT there was none.
         *
         * These need opposite fixes and an operator cannot guess which: told
         * NO_TEXT they will go and look at the part, when the actual answer may
         * be that the region handed in is the whole picture, or that the
         * characters are a handful of pixels tall. The reason the boxes were
         * refused is already recorded per box -- it just has to be carried out
         * instead of being flattened into "no text".
         */
        int guarded = 0, tooSmall = 0;
        double worstFraction = 0;
        std::string smallDetail;
        for (const BoxReport &br : r.boxes) {
            if (br.refusedByGuard) {
                ++guarded;
                worstFraction = std::max(worstFraction, br.frameFraction);
            }
            if (br.grouperWhy.find("TEXT_TOO_SMALL") != std::string::npos) {
                ++tooSmall;
                if (smallDetail.empty()) smallDetail = br.grouperWhy;
            }
        }

        if (guarded > 0 && guarded == int(r.boxes.size())) {
            r.reason = verify::Reason::RegionTooLarge;
            r.detail = cv::format(
                "every region offered was too large to be a marking -- the largest "
                "covers %.0f%% of the frame, and the limit is %.0f%%. Draw the box "
                "round the text rather than round the part. Grouping a whole frame "
                "costs seconds and its answer is meaningless, so it is refused "
                "rather than attempted.",
                worstFraction * 100, p.group.maxFrameFraction * 100);
        } else if (tooSmall > 0 && tooSmall == int(r.boxes.size())) {
            r.reason = verify::Reason::TextTooSmall;
            r.detail = "every region held characters too small to resolve: "
                     + smallDetail
                     + ". This is a camera and optics problem, not a part problem -- "
                       "a partial read of an unresolvable row looks downstream exactly "
                       "like missing characters on a good part.";
        } else if (p.mode == Mode::Detector && r.boxes.empty()) {
            r.reason = verify::Reason::NoText;
            r.detail = "the detector found no text in this region. A marking of ONE "
                       "character is not detected by this detector at all: draw an ROI "
                       "around it and use the bypass run mode.";
        } else {
            r.reason = verify::Reason::NoText;
            r.detail = cv::format(
                "%zu region(s) were examined and none held components spaced and sized "
                "like characters on a line", r.boxes.size());
            if (!smallDetail.empty()) r.detail += " (" + smallDetail + ")";
        }
        r.timing.totalMs = msSince(tAll);
        return r;
    }

    /* biggest first, so the cap keeps the most promising */
    std::sort(lines.begin(), lines.end(), [](const Line &a, const Line &b) {
        return a.inFrame.area() > b.inFrame.area();
    });
    if (int(lines.size()) > p.topK) lines.resize(size_t(p.topK));

    // ── 3. read each line ─────────────────────────────────────────────────
    for (const Line &L : lines) {
        Candidate c;
        c.boxIndex = L.boxIndex;

        cv::Rect crop = L.inFrame;
        const int pad = std::max(2, int(crop.height * p.cropPadFrac));
        crop.x -= pad; crop.y -= pad; crop.width += 2 * pad; crop.height += 2 * pad;
        crop &= full;
        if (crop.width < 16 || crop.height < 8) continue;
        c.crop = crop;
        c.lineBox = L.inFrame;

        /*
         * Bypass the detector for this read: the line has already been located,
         * and letting the detector loose inside a crop of one line is how a row
         * gets split or merged a second time.
         */
        const auto tR = Clock::now();
        OcrRawResult rec;
        if (L.detIndex >= 0) {
            /*
             * VisionInspectionWizard: a DETECTOR box is read from the detector
             * pass itself -- the reading vizbot's released `ocr` feature reports
             * for it -- rather than re-cropped with padding and read again.
             * The engine recognised the box at its own rectified crop, so its
             * character spans are fractions of that box: the box is the crop.
             */
            rec = oneRegion(detRaw, L.detIndex);
            crop = L.inFrame & full;
            c.crop = crop;
        } else {
            engine.setBypassDetection(true);
            rec = engine.runOCR(frame(crop).clone());
            engine.setBypassDetection(false);
        }
        c.recogniseMs = msSince(tR);
        r.timing.recogniseMs += c.recogniseMs;
        ++r.timing.recognitions;

        /*
         * The line reader found nothing in this crop.
         *
         * In LINE mode that is the end of this candidate. In CHAR mode it is
         * not: the character path does not depend on the line reader, and
         * dropping out here would mean a recipe that chose character-by-
         * character verification silently got nothing whenever the shared
         * recogniser declined -- which is exactly the case it was chosen for.
         * In HYBRID it is a DISAGREEMENT, and reporting it is the whole point.
         */
        const bool lineRead = rec.count() > 0;
        if (!lineRead && p.reader == Reader::Line) continue;
        if (msSince(tAll) > p.maxTotalMs) {
            r.reason = verify::Reason::Timeout;
            r.detail = cv::format("stopped after %.0f ms while reading; the hard "
                                  "cap is %.0f ms", msSince(tAll), p.maxTotalMs);
            r.timing.totalMs = msSince(tAll);
            return r;
        }
        if (lineRead) {
            c.text = rec.texts[0];
            c.conf = rec.scores[0];

            /*
             * Where the recogniser saw each character, from its own timestep
             * spans. Kept so a report always has something per-character to
             * show, including when there is no reference to align against --
             * the case an operator is in when they first point this at a part.
             */
            if (!rec.charSpans.empty()) {
                const std::vector<cv::Vec2f> &spans = rec.charSpans[0];
                const std::vector<float> *scores =
                    rec.charScores.empty() ? nullptr : &rec.charScores[0];
                const std::vector<std::string> *runners =
                    rec.charRunnerUp.empty() ? nullptr : &rec.charRunnerUp[0];
                const std::vector<float> *runnerScores =
                    rec.charRunnerUpScores.empty() ? nullptr
                                                   : &rec.charRunnerUpScores[0];
                for (size_t k = 0; k < spans.size(); ++k) {
                    Candidate::ReadChar out;
                    /* The span is a fraction of the crop's width, so one
                     * multiplication puts it in frame coordinates -- the crop
                     * is what the recogniser was given. */
                    const int x0 = crop.x + int(spans[k][0] * crop.width);
                    const int x1 = crop.x + int(spans[k][1] * crop.width);
                    out.box = cv::Rect(x0, crop.y, std::max(1, x1 - x0), crop.height)
                              & full;
                    if (k < c.text.size()) out.label = std::string(1, c.text[k]);
                    if (scores && k < scores->size()) out.score = (*scores)[k];
                    if (runners && k < runners->size()) out.runnerUp = (*runners)[k];
                    if (runnerScores && k < runnerScores->size())
                        out.runnerUpScore = (*runnerScores)[k];
                    c.readChars.push_back(out);
                }
            }
        }

        // ── 4. align against each reference, keep the best ────────────────
        if (lineRead && !expected.empty() && !rec.logits.empty()
                     && !rec.logits[0].empty()) {
            const auto tA = Clock::now();
            ctc::AlignParams ap = p.align;
            ap.input = rec.logitsAreProbabilities ? ctc::AlignParams::Input::Probabilities
                                                  : ctc::AlignParams::Input::Logits;
            double best = 1e18;
            for (size_t e = 0; e < expected.size(); ++e) {
                if (expected[e].empty()) continue;
                const ctc::AlignResult a = ctc::align(rec.logits[0].data(),
                                                      rec.logitsT[0], rec.logitsC[0],
                                                      expected[e], ap);
                if (a.ok && a.gapPerChar < best) {
                    best = a.gapPerChar;
                    c.align = a;
                    c.aligned = true;
                    c.gapPerChar = a.gapPerChar;
                    c.matchedReference = int(e);
                }
            }
            r.timing.alignMs += msSince(tA);
        }

        /*
         * ── 4b. the character-by-character path ────────────────────────────
         *
         * Runs on the SAME crop the line reader was given, so the two are
         * looking at the same pixels and a disagreement between them is about
         * the characters rather than about the framing.
         */
        if (p.reader != Reader::Line) {
            const cv::Mat rowGrey = greyOf(frame(crop));
            charseg::Params sp = p.segment;
            /*
             * The expected count comes from the reference, where there is one.
             * It only chooses among segmentations the ink already supports --
             * see CharSegment.h: it can never add a cell over blank metal,
             * which is what keeps a missing character missing.
             */
            if (c.matchedReference >= 0
                && size_t(c.matchedReference) < references.size())
                sp.expectedCount = int(references[size_t(c.matchedReference)].size());
            else if (references.size() == 1)
                sp.expectedCount = int(references[0].size());

            const auto tS = Clock::now();
            c.cells = charseg::segment(rowGrey, sp);
            c.segmentMs = msSince(tS);
            r.timing.segmentMs += c.segmentMs;

            /*
             * ONE character means one cell, here as well as in teaching.
             *
             * The Teach tab collapses the cut when the operator says the
             * region holds a single character: a stamped glyph whose strokes
             * do not touch segments into several pieces, none of which is the
             * character, so they are taken together. Reading did not do the
             * same, and that asymmetry made a single-character recipe
             * impossible to satisfy -- the taught glyph was the whole letter
             * and the read glyphs were its fragments. On a real part the
             * identical image, taught and then run, matched itself at 0.28
             * and came back "??".
             *
             * The count is the recipe's own expected string, so this fires
             * only where the operator has said there is one character. It can
             * merge cells; it can never invent one over blank metal, which is
             * what keeps a missing character missing.
             */
            if (c.cells.ok && sp.expectedCount == 1 && c.cells.cells.size() > 1) {
                cv::Rect united = c.cells.cells.front().box;
                int parts = 0;
                for (const charseg::Cell &cell : c.cells.cells) {
                    united |= cell.box;
                    parts += cell.parts;
                }
                charseg::Cell whole;
                whole.box = united;
                whole.origin = charseg::Origin::Merged;
                whole.parts = parts;
                whole.inkFraction = c.cells.cells.front().inkFraction;
                whole.widthOverPitch = 1.0;
                whole.note = "one character, from "
                           + std::to_string(c.cells.cells.size()) + " ink groups";
                c.cells.merges += int(c.cells.cells.size()) - 1;
                c.cells.splits = 0;
                c.cells.cells.assign(1, whole);
                c.cells.medianWidth = united.width;
                c.cells.medianHeight = united.height;
                c.cells.medianPitch = united.width;
            }

            c.segmented = c.cells.ok;

            if (c.cells.ok && p.classifier && p.classifier->trained()) {
                const auto tC = Clock::now();
                std::string spelled;
                for (const charseg::Cell &cell : c.cells.cells) {
                    const cv::Rect box = cell.box & cv::Rect(0, 0, rowGrey.cols,
                                                             rowGrey.rows);
                    charclass::Prediction pr;
                    if (box.width >= 2 && box.height >= 2)
                        pr = p.classifier->classify(rowGrey(box));
                    else
                        pr.why = "the cell is smaller than a character";
                    c.cellLabels.push_back(pr);
                    /* An UNKNOWN cell is a '?' in the spelled string, never
                     * the nearest class: the text this produces is used to
                     * compare the two readers, and quietly filling a hole with
                     * a guess would make them agree about a character neither
                     * of them read. */
                    spelled += pr.decided && !pr.label.empty() ? pr.label : "?";
                }
                c.charText = spelled;
                c.classifyMs = msSince(tC);
                r.timing.classifyMs += c.classifyMs;
            }

            /*
             * ── the binding, and the disagreement ──────────────────────────
             *
             * Each cell is bound to the emitted character whose CTC span
             * overlaps it most, left to right and without crossing. Both
             * sequences are in reading order on the part, so a binding that
             * reorders them is wrong by construction and the monotonic walk is
             * not a simplification but the correct constraint.
             */
            if (p.reader == Reader::Hybrid) {
                c.readersCompared = true;
                if (!c.cells.ok) {
                    c.readersAgree = false;
                    c.readerDisagreement =
                        std::string("the character path found no characters in the row "
                                    "the line reader read as \"") + c.text + "\": "
                        + charseg::whyName(c.cells.why) + " -- " + c.cells.detail;
                } else if (!p.classifier || !p.classifier->trained()) {
                    c.readersAgree = false;
                    c.readerDisagreement =
                        cv::format("the character path cut the row into %zu cell(s) but "
                                   "this recipe has no trained classifier, so they "
                                   "cannot be named and the two readers cannot be "
                                   "compared", c.cells.cells.size());
                } else {
                    std::vector<cv::Vec2f> spans;
                    if (lineRead && !rec.charSpans.empty()) spans = rec.charSpans[0];
                    c.boundTo.assign(c.cells.cells.size(), -1);

                    if (spans.empty()) {
                        /* With no spans there is no position information from
                         * the line reader, so only the COUNT and the string can
                         * be compared. Said explicitly rather than treated as
                         * agreement. */
                        if (c.charText.size() != c.text.size()) {
                            c.readersAgree = false;
                            c.readerDisagreement = cv::format(
                                "the line reader read %zu character(s) (\"%s\") and the "
                                "character path found %zu (\"%s\")", c.text.size(),
                                c.text.c_str(), c.charText.size(), c.charText.c_str());
                        }
                    } else {
                        int next = 0;
                        for (size_t k = 0; k < c.cells.cells.size(); ++k) {
                            const cv::Rect &b = c.cells.cells[k].box;
                            const double lo = double(b.x) / std::max(1, rowGrey.cols);
                            const double hi = double(b.x + b.width)
                                            / std::max(1, rowGrey.cols);
                            int bestAt = -1; double bestOv = 0;
                            for (int e = next; e < int(spans.size()); ++e) {
                                const double sl = spans[size_t(e)][0];
                                const double sh = spans[size_t(e)][1];
                                const double ov = std::min(hi, sh) - std::max(lo, sl);
                                if (ov > bestOv) { bestOv = ov; bestAt = e; }
                            }
                            if (bestAt >= 0) { c.boundTo[k] = bestAt; next = bestAt + 1; }
                        }

                        /* Where the two differ, and in what way. */
                        std::vector<std::string> notes;
                        for (size_t k = 0; k < c.boundTo.size(); ++k) {
                            if (c.boundTo[k] < 0) {
                                notes.push_back(cv::format(
                                    "cell %zu has ink but the line reader emitted "
                                    "nothing there", k));
                                continue;
                            }
                            const size_t e = size_t(c.boundTo[k]);
                            if (e >= c.text.size() || k >= c.cellLabels.size()) continue;
                            const std::string lineCh(1, c.text[e]);
                            const charclass::Prediction &pr = c.cellLabels[k];
                            if (!pr.decided) {
                                notes.push_back(cv::format(
                                    "cell %zu: the line reader read '%s' and the "
                                    "classifier will not name it", k, lineCh.c_str()));
                            } else if (pr.label != lineCh) {
                                notes.push_back(cv::format(
                                    "cell %zu: the line reader read '%s' and the "
                                    "classifier reads '%s'", k, lineCh.c_str(),
                                    pr.label.c_str()));
                            }
                        }
                        int bound = 0;
                        for (int b2 : c.boundTo) if (b2 >= 0) ++bound;
                        if (bound < int(c.text.size()))
                            notes.push_back(cv::format(
                                "the line reader emitted %zu character(s) and only %d "
                                "of them sit over a cell", c.text.size(), bound));
                        if (!notes.empty()) {
                            c.readersAgree = false;
                            std::string all;
                            for (size_t n = 0; n < notes.size(); ++n) {
                                if (n) all += "; ";
                                all += notes[n];
                            }
                            c.readerDisagreement = all;
                        }
                    }
                }
            }
        }

        /* ── 4c. the shape of the reading ─────────────────────────────────── */
        if (!p.formatTemplate.empty()) {
            c.formatChecked = true;
            /* Checked on what the LINE reader read, because that is the string
             * the reference is matched against. In CHAR mode there is no line
             * reading to check, so the cells' spelling stands in. */
            c.formatCheck = format::check(
                p.reader == Reader::Char && !c.charText.empty() ? c.charText : c.text,
                p.formatTemplate);
        }

        // ── 5. the pixels under each expected character ───────────────────
        if (c.aligned) {
            const auto tE = Clock::now();
            std::vector<cv::Point> quad;
            if (!rec.boxes.empty() && rec.boxes[0].size() >= 4)
                for (const auto &pt : rec.boxes[0]) quad.push_back(cv::Point(pt));
            else
                quad = { {0, 0}, {crop.width, 0}, {crop.width, crop.height},
                         {0, crop.height} };
            std::vector<cv::Vec2f> slices;
            if (!rec.charSpans.empty()) slices = rec.charSpans[0];
            c.glyphs = glyphbox::tighten(frame(crop).clone(), quad, slices, p.boxes);
            c.evidenceMs = msSince(tE);
            r.timing.evidenceMs += c.evidenceMs;
        }
        /* Something has to have been read, by one route or the other. */
        if (!lineRead && !c.segmented) continue;
        r.candidates.push_back(c);
    }

    if (r.candidates.empty()) {
        r.reason = verify::Reason::NoText;
        r.detail = std::string("lines were found but none of them produced a reading (")
                 + readerName(p.reader) + ")";
        r.timing.totalMs = msSince(tAll);
        return r;
    }

    // ── 6. which line counts ──────────────────────────────────────────────
    //
    // Whatever the policy, the choice is STATED. A reading that arrives without
    // a reason for the row it came from cannot be argued with, and on a part
    // carrying two rows that is the difference between reading the part number
    // and reading the date code.
    r.chosen = 0;

    /*
     * Measurements of each candidate row, taken once so every policy below
     * reads the same numbers.
     *
     * `sharpness` is the variance of the Laplacian over the row's own crop,
     * normalised by the crop's contrast so a faint sharp row is not beaten by
     * a blurred bright one -- sharpness is about edges, not about brightness.
     * `inkFraction` and `height` come from the row the grouper found.
     */
    struct RowStat { double sharpness = 0, ink = 0, height = 0; };
    std::vector<RowStat> stat(r.candidates.size());
    const bool needStats = p.rowPolicy == RowPolicy::Sharpest
                        || p.rowPolicy == RowPolicy::MostInk
                        || p.rowPolicy == RowPolicy::Tallest;
    if (needStats) {
        for (size_t i = 0; i < r.candidates.size(); ++i) {
            const cv::Rect cr = r.candidates[i].crop & full;
            if (cr.width < 4 || cr.height < 4) continue;
            const cv::Mat grey = greyOf(frame(cr));
            stat[i].height = cr.height;
            if (p.rowPolicy == RowPolicy::Sharpest) {
                cv::Mat lap;
                cv::Laplacian(grey, lap, CV_64F);
                cv::Scalar mu, sigma, gmu, gsigma;
                cv::meanStdDev(lap, mu, sigma);
                cv::meanStdDev(grey, gmu, gsigma);
                stat[i].sharpness = gsigma[0] > 1.0 ? (sigma[0] * sigma[0]) / gsigma[0]
                                                    : sigma[0] * sigma[0];
            }
            if (p.rowPolicy == RowPolicy::MostInk) {
                const cv::Mat ink = linegroup::inkOf(grey);
                stat[i].ink = ink.empty() ? 0.0
                            : cv::countNonZero(ink) / double(ink.total());
            }
        }
    }

    switch (p.rowPolicy) {
    case RowPolicy::BestMatch: {
        if (!expected.empty()) {
            bool any = false;
            for (size_t i = 0; i < r.candidates.size(); ++i) {
                if (!r.candidates[i].aligned) continue;
                if (!any || r.candidates[i].gapPerChar
                            < r.candidates[size_t(r.chosen)].gapPerChar) {
                    r.chosen = int(i);
                    any = true;
                }
            }
            if (any) {
                r.chosenBecause =
                    cv::format("best match to reference %d (gap/char %.3f, a "
                               "diagnostic)",
                               r.candidates[size_t(r.chosen)].matchedReference,
                               r.candidates[size_t(r.chosen)].gapPerChar);
                break;
            }
        }

        /*
         * Nothing to match against, so there is nothing to match BY.
         *
         * The fallback was the largest line, and on a real part that is close
         * to arbitrary -- a box being biggest says nothing about whether the
         * row inside it was read. So the candidate that READ THE MOST
         * characters wins, with confidence breaking a tie.
         *
         * Safe precisely because there is no reference: with nothing to verify
         * against there is no verdict for this to influence, and it decides
         * only which reading is REPORTED. The moment a reference exists the
         * branch above takes over, and the choice is made by match -- the only
         * selector that cannot be fooled by a crisp row carrying wrong text.
         */
        for (size_t i = 0; i < r.candidates.size(); ++i) {
            const Candidate &best = r.candidates[size_t(r.chosen)];
            const Candidate &here = r.candidates[i];
            if (here.text.size() > best.text.size()
                || (here.text.size() == best.text.size() && here.conf > best.conf))
                r.chosen = int(i);
        }
        {
            const Candidate &chosen = r.candidates[size_t(r.chosen)];
            r.chosenBecause = cv::format(
                "longest reading of %zu candidate row(s): %zu character(s) at "
                "confidence %.2f. No reference aligned, so the row cannot be chosen "
                "by match and this decides only which reading is REPORTED",
                r.candidates.size(), chosen.text.size(), chosen.conf);
        }
        break;
    }
    case RowPolicy::Sharpest: {
        for (size_t i = 1; i < r.candidates.size(); ++i)
            if (stat[i].sharpness > stat[size_t(r.chosen)].sharpness) r.chosen = int(i);
        r.chosenBecause = cv::format("sharpest row (edge energy %.1f, over %zu "
                                     "candidate(s)); NOTE this policy has no opinion "
                                     "about WHICH string it is looking at",
                                     stat[size_t(r.chosen)].sharpness,
                                     r.candidates.size());
        break;
    }
    case RowPolicy::Tallest: {
        for (size_t i = 1; i < r.candidates.size(); ++i)
            if (stat[i].height > stat[size_t(r.chosen)].height) r.chosen = int(i);
        r.chosenBecause = cv::format("tallest row (%.0f px, over %zu candidate(s)); "
                                     "NOTE this policy has no opinion about WHICH "
                                     "string it is looking at",
                                     stat[size_t(r.chosen)].height, r.candidates.size());
        break;
    }
    case RowPolicy::MostInk: {
        for (size_t i = 1; i < r.candidates.size(); ++i)
            if (stat[i].ink > stat[size_t(r.chosen)].ink) r.chosen = int(i);
        r.chosenBecause = cv::format("most ink (%.3f of the row, over %zu candidate(s)); "
                                     "NOTE this policy has no opinion about WHICH "
                                     "string it is looking at",
                                     stat[size_t(r.chosen)].ink, r.candidates.size());
        break;
    }
    case RowPolicy::AllRows: {
        /*
         * Every row has to verify. The chosen one is the first that FAILS, so
         * the verdict reports a real failure rather than whichever row happened
         * to be read first -- "all rows" meaning "all rows must be right" is
         * the only reading of the policy that degrades toward NG.
         */
        int firstBad = -1;
        for (size_t i = 0; i < r.candidates.size(); ++i) {
            const Candidate &cc = r.candidates[i];
            const bool bad = !cc.aligned
                          || (cc.formatChecked && !cc.formatCheck.ok)
                          || (cc.readersCompared && !cc.readersAgree);
            if (bad) { firstBad = int(i); break; }
        }
        r.chosen = firstBad >= 0 ? firstBad : 0;
        r.chosenBecause = firstBad >= 0
            ? cv::format("all %zu row(s) must verify, and row %d is the first that does "
                         "not", r.candidates.size(), firstBad)
            : cv::format("all %zu row(s) verified; reporting the first",
                         r.candidates.size());
        break;
    }
    }

    // ── 7. the verdict, if this recipe is allowed to produce one ──────────
    const Candidate &c = r.candidates[size_t(r.chosen)];
    if (c.aligned && c.matchedReference >= 0) {
        std::vector<std::string> labels;
        for (int cl : expected[size_t(c.matchedReference)])
            labels.push_back(cl >= 0 && cl < int(charList.size())
                             ? charList[size_t(cl)] : std::string("?"));
        /*
         * What the PICTURE says, before any character is judged.
         *
         * These three were measured by nothing and so could never refuse: a
         * row at eight grey levels, a row with a specular highlight across it,
         * and a row running out of the region all reached the character tests
         * and were judged there. That is the wrong place for them. A row at
         * eight grey levels is a LIGHTING fault, and reporting it as four
         * degraded characters sends the operator to look at the part instead of
         * at the lamp.
         */
        verify::Imaging img;
        img.haveRow      = true;
        img.rowContrast  = c.glyphs.medianContrast;
        img.charHeightPx = c.glyphs.textBand.height;
        {
            const cv::Mat rowGrey = greyOf(frame(c.crop & full));
            if (!rowGrey.empty()) {
                /*
                 * Contrast as the row's own spread in GREY LEVELS, absolute
                 * rather than a ratio: this is a statement about the picture,
                 * and a ratio to the row's own median would be 1.0 on a row
                 * that is uniformly too faint to read.
                 */
                cv::Scalar mu, sigma;
                cv::meanStdDev(rowGrey, mu, sigma);
                if (img.rowContrast <= 0) img.rowContrast = sigma[0];

                /*
                 * Glare as the fraction of the row at saturation. Counted at
                 * the top of the range rather than by a threshold on
                 * brightness, because a bright PART is not glare -- a
                 * saturated pixel carries no information at all, which is what
                 * makes it different from a merely light one.
                 */
                const int sat = cv::countNonZero(rowGrey >= 250);
                img.glareFrac = sat / double(rowGrey.total());
            }

            /*
             * Does the row reach the edge of the region the operator drew?
             *
             * If it does, the marking may continue outside it and the reading
             * is a fragment of the real string -- which is indistinguishable
             * downstream from characters missing off the end of a good part.
             * Measured against the ORIGINAL roi, not the padded crop, because
             * the padding is this code's own and is not where the operator
             * stopped drawing.
             */
            const cv::Rect &lb = c.lineBox;
            /*
             * Slack is a fraction of the row's own height, so the test means
             * the same thing on a tall marking and a small one. It is the
             * LINE's box, not the padded crop: the padding is this code's own
             * and would make a centred row look truncated.
             */
            const int slack = std::max(2, int(lb.height * 0.15));
            img.touchesRoiEdge =
                   lb.x <= roi.x + slack
                || lb.y <= roi.y + slack
                || lb.x + lb.width  >= roi.x + roi.width  - slack
                || lb.y + lb.height >= roi.y + roi.height - slack;
            /*
             * In BYPASS the region IS the text, so of course the row reaches
             * its edges; the operator said that is where the text is. The test
             * only means something where something else chose the region.
             */
            if (p.mode != Mode::Detector) img.touchesRoiEdge = false;
        }
        /*
         * Everything the LINE path alone does not produce. An Extras nobody
         * filled in carries no classifier opinion and no disagreement, which
         * is exactly LINE behaviour -- so a recipe that never chose CHAR is
         * judged by the same code on the same evidence as before.
         */
        verify::Extras extra;
        extra.readersCompared = c.readersCompared;
        extra.readersAgree = c.readersAgree;
        extra.readerDisagreement = c.readerDisagreement;
        extra.formatChecked = c.formatChecked;
        extra.formatOk = !c.formatChecked || c.formatCheck.ok;
        if (c.formatChecked) extra.formatDetail = c.formatCheck.summary();

        /*
         * The classifier's opinion, per EXPECTED position rather than per cell.
         *
         * In HYBRID the binding says which cell sits under which emitted
         * character, and the alignment says which emitted character answers
         * which expected one -- so the cell for expected position i is the one
         * bound to emission i. Where that chain is broken the position simply
         * has no classifier opinion, and an absent opinion never votes PASS.
         */
        if (p.reader != Reader::Line && !c.cellLabels.empty()) {
            extra.classifier.resize(labels.size());
            for (size_t k = 0; k < c.boundTo.size() && k < c.cellLabels.size(); ++k) {
                const int e = c.boundTo[k];
                if (e < 0 || size_t(e) >= labels.size()) continue;
                const charclass::Prediction &pr = c.cellLabels[k];
                verify::ClassifierEvidence ev;
                ev.present = true;
                ev.decided = pr.decided;
                ev.label = pr.label;
                ev.runnerUp = pr.runnerUp;
                ev.confidence = pr.confidence;
                ev.margin = pr.margin;
                ev.thinlyTaught = pr.thinlyTaught;
                ev.why = pr.why;
                extra.classifier[size_t(e)] = ev;
            }
            /* CHAR mode has no emission spans to bind through, so the cells are
             * taken in order against the expected positions. The count having
             * to match is not a convenience: a different count IS the finding,
             * and it reaches the verdict as MISSING or EXTRA rather than being
             * absorbed by a lenient pairing. */
            if (p.reader == Reader::Char && c.boundTo.empty()) {
                for (size_t k = 0; k < c.cellLabels.size() && k < labels.size(); ++k) {
                    const charclass::Prediction &pr = c.cellLabels[k];
                    verify::ClassifierEvidence ev;
                    ev.present = true;
                    ev.decided = pr.decided;
                    ev.label = pr.label;
                    ev.runnerUp = pr.runnerUp;
                    ev.confidence = pr.confidence;
                    ev.margin = pr.margin;
                    ev.thinlyTaught = pr.thinlyTaught;
                    ev.why = pr.why;
                    extra.classifier[k] = ev;
                }
            }
        }

        r.verdict = verify::judge(img, c.align, c.glyphs, labels, nullptr,
                                  p.limits, extra);
        /*
         * A verdict only counts when the recipe was calibrated. Uncalibrated,
         * the layer refuses with NOT_CALIBRATED, and that refusal is reported as
         * what it is -- an evaluation -- rather than dressed up as a result.
         */
        r.haveVerdict = p.limits.calibrated
                     && r.verdict.reason != verify::Reason::NotCalibrated;
    }

    r.ok = true;
    r.reason = verify::Reason::None;
    r.timing.totalMs = msSince(tAll);
    return r;
}

cv::Mat annotate(const cv::Mat &frame, const Result &r,
                 const std::vector<std::string> &labels)
{
    cv::Mat out;
    if (frame.empty()) return out;
    if (frame.channels() == 1) cv::cvtColor(frame, out, cv::COLOR_GRAY2BGR);
    else                       out = frame.clone();

    for (const BoxReport &b : r.boxes)
        cv::rectangle(out, b.rect,
                      b.refusedByGuard ? cv::Scalar(0, 0, 200)
                                       : cv::Scalar(120, 120, 120), 1);

    for (size_t i = 0; i < r.candidates.size(); ++i) {
        const Candidate &c = r.candidates[i];
        const bool pick = int(i) == r.chosen;
        cv::rectangle(out, c.crop, pick ? cv::Scalar(0, 220, 0)
                                        : cv::Scalar(0, 150, 255), pick ? 2 : 1);
        if (!pick) continue;

        for (size_t g = 0; g < c.glyphs.glyphs.size(); ++g) {
            const glyphbox::Glyph &G = c.glyphs.glyphs[g];
            if (G.quad.size() != 4) continue;
            cv::Scalar col(0, 220, 0);
            if (g < c.align.chars.size()) {
                switch (c.align.chars[g].status) {
                case ctc::CharStatus::MISMATCH:       col = cv::Scalar(0, 0, 230); break;
                case ctc::CharStatus::MISSING:        col = cv::Scalar(0, 140, 255); break;
                case ctc::CharStatus::LOW_CONFIDENCE: col = cv::Scalar(0, 200, 255); break;
                case ctc::CharStatus::UNREADABLE:     col = cv::Scalar(200, 0, 200); break;
                default: break;
                }
            }
            if (!G.found) col = cv::Scalar(0, 140, 255);
            std::vector<cv::Point> q;
            for (const cv::Point &pt : G.quad) q.push_back(pt + c.crop.tl());
            cv::polylines(out, q, true, col, 1);
        }
        cv::putText(out, c.text, cv::Point(c.crop.x, std::max(18, c.crop.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 220, 0), 2, cv::LINE_AA);
    }
    (void)labels;
    return out;
}

} // namespace readpipe

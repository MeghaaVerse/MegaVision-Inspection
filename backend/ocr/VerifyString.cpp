#include "VerifyString.h"

#include <cstdio>

namespace verify {

const char *reasonName(Reason r)
{
    switch (r) {
    case Reason::None:                return "OK";
    case Reason::NoText:              return "NO_TEXT";
    case Reason::LowContrast:         return "LOW_CONTRAST";
    case Reason::Glare:               return "GLARE";
    case Reason::RoiTruncated:        return "ROI_TRUNCATED";
    case Reason::SkewExceeded:        return "SKEW_EXCEEDED";
    case Reason::TextTooSmall:        return "TEXT_TOO_SMALL";
    case Reason::AmbiguousRow:        return "AMBIGUOUS_ROW";
    case Reason::NoReference:         return "NO_REFERENCE";
    case Reason::AmbiguousReference:  return "AMBIGUOUS_REFERENCE";
    case Reason::NotCalibrated:       return "NOT_CALIBRATED";
    case Reason::UnmappableReference: return "UNMAPPABLE_REFERENCE";
    case Reason::CharacterMissing:    return "CHARACTER_MISSING";
    case Reason::CharacterUnreadable: return "CHARACTER_UNREADABLE";
    case Reason::CharacterMismatch:   return "CHARACTER_MISMATCH";
    case Reason::LowConfidence:       return "LOW_CONFIDENCE";
    case Reason::GlyphDegraded:       return "GLYPH_DEGRADED";
    case Reason::ExtraCharacter:      return "EXTRA_CHARACTER";
    case Reason::AlignmentRefused:    return "ALIGNMENT_REFUSED";
    case Reason::Timeout:             return "TIMEOUT";
    case Reason::RegionTooLarge:      return "REGION_TOO_LARGE";
    case Reason::UnsupportedLayout:   return "UNSUPPORTED_LAYOUT";
    case Reason::FormatViolation:     return "FORMAT_VIOLATION";
    case Reason::SegmentationDisagreement: return "SEGMENTATION_DISAGREEMENT";
    case Reason::ClassifierUnknown:   return "CLASSIFIER_UNKNOWN";
    case Reason::NoMeasurementReference: return "NO_MEASUREMENT_REFERENCE";
    }
    return "?";
}

const char *sourceName(Source s)
{
    switch (s) {
    case Source::None:      return "-";
    case Source::Alignment: return "alignment";
    case Source::Pixels:    return "pixels";
    case Source::Exemplar:  return "exemplar";
    case Source::Imaging:   return "imaging";
    case Source::Reference: return "reference";
    case Source::Classifier: return "classifier";
    case Source::Format:     return "format";
    }
    return "?";
}

std::string Verdict::summary() const
{
    if (pass) return "PASS";
    char buf[192];
    if (failedAt >= 0 && failedAt < int(chars.size()))
        std::snprintf(buf, sizeof(buf), "NG %s at %d (expected \"%s\", %s)",
                      reasonName(reason), failedAt,
                      chars[size_t(failedAt)].label.c_str(), sourceName(source));
    else
        std::snprintf(buf, sizeof(buf), "NG %s (%s)%s%s", reasonName(reason),
                      sourceName(source), detail.empty() ? "" : ": ", detail.c_str());
    return buf;
}

namespace {

Verdict ng(Reason r, Source s, const std::string &detail = std::string())
{
    Verdict v;
    v.pass = false;
    v.reason = r;
    v.source = s;
    v.detail = detail;
    return v;
}

} // namespace

Verdict checkImaging(const Imaging &img, const Limits &lim)
{
    /*
     * Order matters: report the most fundamental problem first. Telling an
     * operator a character is degraded when the real trouble is that the light
     * is blown out sends them to fix the wrong thing.
     */
    if (lim.guardNoText && !img.haveRow)
        return ng(Reason::NoText, Source::Imaging, "no row was found in the region");

    if (img.rowAmbiguous)
        return ng(Reason::AmbiguousRow, Source::Imaging,
                  "two lines scored too alike to choose between");

    if (lim.guardGlare && lim.maxGlareFrac > 0 && img.glareFrac > lim.maxGlareFrac) {
        char d[96];
        std::snprintf(d, sizeof(d), "%.0f%% of the row is saturated, limit %.0f%%",
                      img.glareFrac * 100, lim.maxGlareFrac * 100);
        return ng(Reason::Glare, Source::Imaging, d);
    }

    if (lim.guardLowContrast && lim.minRowContrast > 0
            && img.rowContrast < lim.minRowContrast) {
        char d[96];
        std::snprintf(d, sizeof(d), "row contrast %.1f levels, limit %.1f",
                      img.rowContrast, lim.minRowContrast);
        return ng(Reason::LowContrast, Source::Imaging, d);
    }

    if (lim.guardTextTooSmall && lim.minCharHeightPx > 0
            && img.charHeightPx > 0 && img.charHeightPx < lim.minCharHeightPx) {
        char d[96];
        std::snprintf(d, sizeof(d), "characters %.0f px tall, limit %.0f",
                      img.charHeightPx, lim.minCharHeightPx);
        return ng(Reason::TextTooSmall, Source::Imaging, d);
    }

    /*
     * A row that reaches the edge of the region may continue outside it, so the
     * reading may be a fragment of the real marking -- and a fragment can match
     * a reference by accident. This is a refusal, not a warning.
     */
    if (lim.guardRoiTruncated && img.touchesRoiEdge)
        return ng(Reason::RoiTruncated, Source::Imaging,
                  "the row reaches the edge of the region; it may be cut off");

    if (img.maxSkewDeg > 0 && std::abs(img.skewDeg) >= img.maxSkewDeg - 1e-6)
        return ng(Reason::SkewExceeded, Source::Imaging,
                  "the row is at the limit of the deskew range");

    Verdict ok;
    ok.pass = true;
    ok.reason = Reason::None;
    return ok;
}

Verdict judge(const Imaging &img,
              const ctc::AlignResult &align,
              const glyphbox::Row &row,
              const std::vector<std::string> &labels,
              const exemplar::Bank *bank,
              const Limits &lim,
              const Extras &extra)
{
    // the picture first
    const Verdict imaging = checkImaging(img, lim);
    if (!imaging.pass) return imaging;

    if (labels.empty())
        return ng(Reason::NoReference, Source::Reference,
                  "no expected string to verify against");

    /*
     * Refusing to judge without calibration is the point, not an inconvenience.
     * The limits are a property of this part and this process; shipping a
     * default would be a guess wearing the clothes of an engineering value, and
     * it would be invisible to whoever later reads the verdict.
     */
    if (!lim.calibrated)
        return ng(Reason::NotCalibrated, Source::Reference,
                  "Teach has not calibrated this recipe's limits");

    /*
     * Calibrated is not a flag somebody can set to mean "go". If there is pixel
     * evidence to judge and nothing to judge it by, the verdict would rest on the
     * alignment alone -- which misses 4 of 60 damaged frames and reads every fade
     * straight through. That is precisely the configuration that ships a wrong
     * part while looking fully configured, so it is refused.
     */
    /*
     * Limits learned from one presentation describe one photograph, not a part.
     * Refusing here is what makes the minimum real: without it, "calibrated"
     * would mean whatever the first good frame happened to look like.
     */
    if (!lim.enoughPresentations()) {
        char d[160];
        std::snprintf(d, sizeof(d),
                      "calibrated from %d independent presentation(s); this recipe "
                      "requires %d", lim.presentations, lim.minPresentations);
        return ng(Reason::NotCalibrated, Source::Reference, d);
    }

    if (!row.glyphs.empty() && !lim.pixelLimitsSet())
        return ng(Reason::NotCalibrated, Source::Reference,
                  "there is pixel evidence but no pixel limit to judge it by; "
                  "the verdict would rest on the alignment alone");

    if (!align.ok)
        return ng(Reason::AlignmentRefused, Source::Alignment, align.why);

    Verdict v;
    v.chars.resize(labels.size());
    v.extras = int(align.extraTimesteps.size());

    for (size_t i = 0; i < labels.size(); ++i) {
        CharVerdict &c = v.chars[i];
        c.label = labels[i];

        if (i >= align.chars.size()) {
            c.reason = Reason::CharacterMissing;
            c.source = Source::Alignment;
            continue;
        }
        const ctc::AlignedChar &a = align.chars[i];
        c.posterior = a.posterior;
        c.margin    = a.margin;
        c.competitorClass = a.competitorClass;

        // ── 1. what the recogniser's own grid says ─────────────────────────
        switch (a.status) {
        case ctc::CharStatus::MISSING:
            c.reason = Reason::CharacterMissing; c.source = Source::Alignment; continue;
        case ctc::CharStatus::UNREADABLE:
            c.reason = Reason::CharacterUnreadable; c.source = Source::Alignment; continue;
        case ctc::CharStatus::MISMATCH:
            c.reason = Reason::CharacterMismatch; c.source = Source::Alignment; continue;
        case ctc::CharStatus::LOW_CONFIDENCE:
            /* LOW_CONFIDENCE never passes in VERIFY_STRING. "Probably right" is
             * not a verdict a part can ship on. */
            c.reason = Reason::LowConfidence; c.source = Source::Alignment; continue;
        case ctc::CharStatus::EXTRA:
        case ctc::CharStatus::OK:
            break;
        }
        if (a.posterior < lim.minPosterior) {
            c.reason = Reason::LowConfidence; c.source = Source::Alignment; continue;
        }
        if (a.margin < lim.minMargin) {
            c.reason = Reason::LowConfidence; c.source = Source::Alignment; continue;
        }

        // ── 2. what the pixels under it say ────────────────────────────────
        if (i < row.glyphs.size()) {
            const glyphbox::Glyph &g = row.glyphs[i];
            c.hadBox = g.found;

            if (g.evidence == glyphbox::Evidence::NoInk) {
                /* nothing marked where this character should be. The alignment
                 * can be perfectly happy here -- it reads faded characters
                 * straight through -- which is the entire reason this source
                 * exists. */
                c.reason = Reason::CharacterMissing; c.source = Source::Pixels; continue;
            }
            if (g.evidence == glyphbox::Evidence::Obscured) {
                c.reason = Reason::CharacterMissing; c.source = Source::Pixels; continue;
            }
            /*
             * What the ratios are taken against.
             *
             * A row with two or more characters is its own reference: they
             * were marked by the same tool, in the same light, at the same
             * magnification, so the median is exactly the thing that cancels
             * out the camera and leaves the part.
             *
             * A row of ONE character is not. Its median IS the character, so
             * every ratio below would come out at exactly 1.000 and pass any
             * limit ever calibrated -- a double punch, a scratch and a
             * half-formed stroke all scoring a perfect 1.000 while the pixel
             * layer reports itself satisfied. That silent hole is why the lone
             * character is measured against the median taught for its own
             * class instead, and why, when the recipe holds no such median, it
             * is refused rather than waved through.
             */
            int foundInRow = 0;
            for (const glyphbox::Glyph &other : row.glyphs)
                if (other.found) ++foundInRow;

            double refArea = row.medianArea, refContrast = row.medianContrast,
                   refStroke = row.medianStroke, refWidth = row.medianWidth;
            if (g.found && foundInRow < 2) {
                const Limits::LabelReference *ref = lim.referenceFor(c.label);
                if (!ref) {
                    c.reason = Reason::NoMeasurementReference;
                    c.source = Source::Pixels;
                    continue;
                }
                refArea     = ref->ink;
                refContrast = ref->contrast;
                refStroke   = ref->stroke;
                refWidth    = ref->width;
            }

            if (g.found && refContrast > 0 && refArea > 0
                        && refStroke > 0 && refWidth > 0) {
                c.inkRatio      = g.inkArea     / refArea;
                c.contrastRatio = g.contrast    / refContrast;
                c.strokeRatio   = g.strokeWidth / refStroke;
                c.widthRatio    = double(g.box.width) / refWidth;

                /* An unset limit is not applied. It never becomes a pass by
                 * default -- it simply means Teach has nothing to say about that
                 * measure yet. */
                const bool faded =
                       (lim.minInkRatio      > 0 && c.inkRatio      < lim.minInkRatio)
                    || (lim.minContrastRatio > 0 && c.contrastRatio < lim.minContrastRatio)
                    || (lim.minStrokeRatio   > 0 && c.strokeRatio   < lim.minStrokeRatio)
                    || (lim.minWidthRatio    > 0 && c.widthRatio    < lim.minWidthRatio);
                /*
                 * Too MUCH ink is also a defect, and a different one: a double
                 * punch raises ink and stroke width without anything being
                 * faint, and a touching pair read as one box is nearly twice
                 * the row's median width. A floor-only verdict is silent on
                 * both.
                 */
                const bool overInked =
                       (lim.maxInkRatio      > 0 && c.inkRatio      > lim.maxInkRatio)
                    || (lim.maxContrastRatio > 0 && c.contrastRatio > lim.maxContrastRatio)
                    || (lim.maxStrokeRatio   > 0 && c.strokeRatio   > lim.maxStrokeRatio)
                    || (lim.maxWidthRatio    > 0 && c.widthRatio    > lim.maxWidthRatio);
                if (faded || overInked) {
                    c.reason = Reason::GlyphDegraded; c.source = Source::Pixels; continue;
                }
            } else if (!g.found) {
                c.reason = Reason::CharacterMissing; c.source = Source::Pixels; continue;
            }
        }

        // ── 3. what it looks like next to a known good one ─────────────────
        if (bank && (lim.minExemplarCorr > 0 || lim.minExemplarOverlap > 0)
                 && i < row.glyphs.size() && row.glyphs[i].found) {
            const glyphbox::Glyph &g = row.glyphs[i];
            const exemplar::Score sc = bank->compare(
                labels[i], exemplar::makeSample(row.strip(g.box), row.ink(g.box)));
            /* A class that was never taught does not vote. It must not vote
             * "pass" either, which is why this only ever adds a refusal. */
            if (sc.compared) {
                c.hadExemplar     = true;
                c.exemplarCorr    = sc.correlation;
                c.exemplarOverlap = sc.overlap;
                if ((lim.minExemplarCorr    > 0 && sc.correlation < lim.minExemplarCorr)
                 || (lim.minExemplarOverlap > 0 && sc.overlap     < lim.minExemplarOverlap)) {
                    c.reason = Reason::GlyphDegraded; c.source = Source::Exemplar; continue;
                }
            }
        }

        // ── 4. what this recipe's own classifier makes of the cell ─────────
        if (i < extra.classifier.size() && extra.classifier[i].present) {
            const ClassifierEvidence &e = extra.classifier[i];
            c.hadClassifier = true;
            c.classifierDecided    = e.decided;
            c.classifierLabel      = e.label;
            c.classifierRunnerUp   = e.runnerUp;
            c.classifierConfidence = e.confidence;
            c.classifierMargin     = e.margin;
            c.classifierThinlyTaught = e.thinlyTaught;

            /*
             * UNKNOWN is a refusal and is honoured whatever the limits say.
             * "Nothing taught here looks like this" does not become acceptable
             * because nobody set a number: the classifier was asked and
             * declined, and an unanswered question is not a pass.
             */
            if (!e.decided) {
                if (lim.refuseClassifierUnknown) {
                    c.reason = Reason::ClassifierUnknown;
                    c.source = Source::Classifier;
                    continue;
                }
            } else {
                /*
                 * The classifier read a DIFFERENT character from the one
                 * expected here. That is a mismatch on its own evidence, not a
                 * low confidence -- the two readers have named two characters.
                 */
                if (!e.label.empty() && e.label != labels[i]) {
                    c.reason = Reason::CharacterMismatch;
                    c.source = Source::Classifier;
                    continue;
                }
                /* A class with no measurable spread has no calibrated
                 * confidence, so its number is not one to judge on. */
                if (e.thinlyTaught && lim.refuseThinlyTaught) {
                    c.reason = Reason::NotCalibrated;
                    c.source = Source::Classifier;
                    continue;
                }
                if ((lim.minClassifierConfidence > 0
                     && e.confidence < lim.minClassifierConfidence)
                 || (lim.minClassifierMargin > 0
                     && e.margin < lim.minClassifierMargin)) {
                    c.reason = Reason::LowConfidence;
                    c.source = Source::Classifier;
                    continue;
                }
            }
        }

        c.ok = true;
        c.reason = Reason::None;
        c.source = Source::None;
    }

    for (size_t i = 0; i < v.chars.size(); ++i) {
        if (v.chars[i].ok) continue;
        v.pass = false;
        v.reason = v.chars[i].reason;
        v.source = v.chars[i].source;
        v.failedAt = int(i);
        return v;
    }

    /*
     * The two readers disagree about what is on the part.
     *
     * An NG, not a tie-break. Picking the more confident reader is picking
     * whichever one happens to be wrong more confidently, and two methods that
     * cannot agree how many characters a part carries are not evidence that it
     * carries the right ones.
     */
    if (extra.readersCompared && !extra.readersAgree && lim.requireReaderAgreement) {
        v.pass = false;
        v.reason = Reason::SegmentationDisagreement;
        v.source = Source::Classifier;
        v.detail = extra.readerDisagreement.empty()
                 ? "the line reader and the character-by-character path disagree"
                 : extra.readerDisagreement;
        return v;
    }

    /*
     * The shape of the reading. Last, because a format violation on a reading
     * that already failed a character is the less useful of the two findings,
     * and reported rather than corrected -- see FormatTemplate.h.
     */
    if (extra.formatChecked && !extra.formatOk) {
        v.pass = false;
        v.reason = Reason::FormatViolation;
        v.source = Source::Format;
        v.detail = extra.formatDetail;
        return v;
    }

    /*
     * A confident emission with no expected counterpart is a refusal. The
     * expected string being present does not make an extra character acceptable:
     * a part marked with the right number AND something else is not the part
     * that was specified.
     */
    if (v.extras > 0) {
        v.pass = false;
        v.reason = Reason::ExtraCharacter;
        v.source = Source::Alignment;
        char d[96];
        std::snprintf(d, sizeof(d), "%d character(s) read with no counterpart in the reference",
                      v.extras);
        v.detail = d;
        return v;
    }

    v.pass = true;
    v.reason = Reason::None;
    return v;
}

} // namespace verify

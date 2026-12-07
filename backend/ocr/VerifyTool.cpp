#include "VerifyTool.h"

#include <algorithm>

#include "CharClassifier.h"
#include "FontLibrary.h"
#include "FormatTemplate.h"
#include "OcrEngineBase.h"
#include "OcrEngineFactory.h"
#include "GlyphSearch.h"
#include "ReadingJudge.h"

#include <QDebug>
#include <QDir>
#include <QFileInfo>

namespace {

readpipe::Mode modeOf(VerifyDetectionMode m)
{
    switch (m) {
    case VerifyDetectionMode::Bypass:         return readpipe::Mode::Bypass;
    case VerifyDetectionMode::FixtureBounded: return readpipe::Mode::FixtureBounded;
    case VerifyDetectionMode::Detector:       break;
    }
    return readpipe::Mode::Detector;
}

readpipe::Reader readerOf(VerifyReaderMode m)
{
    switch (m) {
    case VerifyReaderMode::Char:   return readpipe::Reader::Char;
    case VerifyReaderMode::Hybrid: return readpipe::Reader::Hybrid;
    case VerifyReaderMode::Line:   break;
    }
    return readpipe::Reader::Line;
}

readpipe::RowPolicy policyOf(int p)
{
    switch (p) {
    case 1: return readpipe::RowPolicy::Sharpest;
    case 2: return readpipe::RowPolicy::Tallest;
    case 3: return readpipe::RowPolicy::MostInk;
    case 4: return readpipe::RowPolicy::AllRows;
    default: break;
    }
    return readpipe::RowPolicy::BestMatch;
}

} // namespace

VerifyTool::VerifyTool()
    : m_modelDir(QStringLiteral("/var/lib/vizbot/paddleocr_ov_qt/models"))
{
}

VerifyTool::~VerifyTool() = default;

void VerifyTool::setModelDir(const QString &dir)
{
    if (dir.isEmpty() || dir == m_modelDir) return;
    m_modelDir = dir;
    m_engine.reset();
    m_initialized = false;
}

void VerifyTool::setParams(const VerifyToolParams &params)
{
    const bool engineChanged = params.engineType != m_params.engineType;
    m_params = params;
    if (engineChanged) {
        m_engine.reset();
        m_initialized = false;
    }
    refreshClassifier();
}

bool VerifyTool::initialize()
{
    if (m_initialized) return true;

    /*
     * The thread count travels through the environment because that is the
     * only hook the shared engines expose, and the engines were deliberately
     * left additive-and-off rather than given a new setter that the released
     * reader would also carry. 0 means "leave the engine's own default".
     */
    if (m_params.threads >= 1 && m_params.threads <= 4)
        qputenv("VIZBOT_OCR_THREADS",
                QByteArray::number(m_params.threads));

    m_engine = OcrEngineFactory::create(m_params.engineType, m_modelDir);
    if (!m_engine) {
        m_error = QStringLiteral("No OCR engine named \"%1\".").arg(m_params.engineType);
        return false;
    }
    if (!m_engine->initialize()) {
        m_error = QStringLiteral(
            "The %1 engine would not load. Check the models under %2.")
            .arg(m_params.engineType, m_modelDir);
        m_engine.reset();
        return false;
    }

    /*
     * The recognition grid, which the released reader never asks for. This is
     * what lets an EXPECTED string be scored instead of an unknown one read,
     * and it is the whole difference between "the reading disagrees" and "the
     * image disagrees, at position 7, by this margin".
     */
    m_engine->setRetainLogits(true);
    m_engine->setMaxSideLen(m_params.maxSideLen);
    m_engine->setUnclipRatio(m_params.unclipRatio);
    m_engine->setDetThreshold(m_params.detThresh);
    m_engine->setBoxThreshold(m_params.boxThresh);
    if (!m_params.charset.isEmpty())
        m_engine->setCharWhitelist(m_params.charset.toStdString());

    m_initialized = true;
    m_error.clear();
    refreshClassifier();
    return true;
}

void VerifyTool::refreshClassifier()
{
    const QString dir = m_params.fontLibraryDir;
    if (dir.isEmpty()) {
        m_library.reset();
        m_classifier.reset();
        m_libraryDir.clear();
        m_libraryHash.clear();
        return;
    }

    if (!m_library || m_libraryDir != dir) {
        auto fresh = std::make_unique<fontlib::Library>();
        if (!fresh->load(dir.toStdString())) {
            m_library.reset();
            m_classifier.reset();
            m_libraryDir.clear();
            m_libraryHash.clear();
            return;
        }
        m_library = std::move(fresh);
        m_libraryDir = dir;
        m_libraryHash.clear();

        /*
         * The REGION the crops were taught at.
         *
         * The region, not the crops. A crop is the cell segmentation found
         * inside the region and is legitimately smaller, so comparing the run
         * region against it reported a mismatch on a recipe that was correct
         * -- which this did, naming "165x99" when the operator had in fact
         * taught at 167x107.
         */
        const fontlib::Census census = m_library->census();
        m_taughtRoi = cv::Rect(census.roiX, census.roiY,
                               census.roiW, census.roiH);
    }

    /*
     * Keyed on the library's CONTENT hash, not on its path. A crop added or
     * removed in the Teach tab changes that hash, so the classifier is rebuilt
     * without a restart -- and a calibration bound to the old hash stops
     * matching, which is the point rather than a side effect.
     */
    const QString hash = QString::fromStdString(m_library->contentHash());
    if (hash == m_libraryHash && m_classifier) return;
    auto trained = std::make_unique<charclass::Classifier>();
    const charclass::TrainReport report = trained->train(*m_library);
    if (!report.ok) {
        m_classifier.reset();
        m_libraryHash.clear();
        return;
    }
    m_classifier = std::move(trained);
    m_libraryHash = hash;
}

VerifyToolResult VerifyTool::run(const cv::Mat &patchBgr,
                                 const QString &runtimeString,
                                 double sourceFrameArea)
{
    VerifyToolResult out;
    static const char *kModes[] = { "DETECTOR", "BYPASS", "FIXTURE" };
    static const char *kReaders[] = { "LINE", "CHAR", "HYBRID" };
    out.detectionMode = kModes[int(m_params.detectionMode)];
    out.readerMode = kReaders[int(m_params.readerMode)];

    if (!m_initialized && !initialize()) {
        out.reason = QStringLiteral("NO_TEXT");
        out.detail = m_error;
        return out;
    }
    if (patchBgr.empty()) {
        out.reason = QStringLiteral("NO_TEXT");
        out.detail = QStringLiteral("empty region");
        return out;
    }
    out.ran = true;

    readpipe::Params rp;
    rp.mode = modeOf(m_params.detectionMode);
    rp.reader = readerOf(m_params.readerMode);
    rp.rowPolicy = policyOf(m_params.rowPolicy);
    rp.topK = m_params.topK;
    rp.maxFrameFraction = m_params.maxFrameFraction;
    rp.maxTotalMs = m_params.maxTotalMs;
    rp.group.minCharHeightPx = m_params.minCharHeightPx;
    rp.group.maxFrameFraction = m_params.maxFrameFraction;
    rp.classifier = m_classifier.get();
    rp.limits = m_params.limits;
    rp.limits.minCharHeightPx = m_params.minCharHeightPx;

    /*
     * EvaluateOnly reads and measures and must never conclude, so the limits
     * are cleared rather than trusted: an uncalibrated set already refuses,
     * but a recipe that was calibrated and later switched to EvaluateOnly
     * would otherwise still carry limits that could produce a PASS.
     */
    if (m_params.judge != VerifyJudge::VerifyString)
        rp.limits = verify::Limits();

    if (!m_params.formatMask.isEmpty()) {
        std::string why;
        if (!format::parseMask(m_params.formatMask.toStdString(),
                               rp.formatTemplate, &why)) {
            /* A recipe fault, reported as one. Ignoring it would turn a
             * mistyped mask into a check that always succeeds. */
            out.reason = QStringLiteral("FORMAT_VIOLATION");
            out.detail = QStringLiteral("the recipe's format mask \"%1\" is not "
                                        "usable: %2")
                             .arg(m_params.formatMask, QString::fromStdString(why));
            return out;
        }
    }

    /*
     * The expected strings. A runtime string from a PLC overrides the recipe's
     * list for this part only and is never written back -- the recipe records
     * what the part FAMILY may say, and the PLC says what THIS part should.
     */
    std::vector<std::string> references;
    if (m_params.acceptRuntimeString && !runtimeString.trimmed().isEmpty()) {
        references.push_back(runtimeString.trimmed().toStdString());
    } else {
        for (const QString &line : m_params.expectedStrings) {
            const QString t = line.trimmed();
            if (!t.isEmpty()) references.push_back(t.toStdString());
        }
    }

    /* The patch is already cropped, so the pipeline is told how big the frame
     * it came from was -- otherwise its size guards see 100% every time. */
    rp.sourceFrameArea = sourceFrameArea;

    /*
     * Has the region moved since the characters were taught?
     *
     * Asked BEFORE reading, because the answer explains a whole frame's worth
     * of refusals and the reading cannot. The taught-font match compares a
     * normalised bitmap, and where the marking is a thin etch on textured
     * metal that bitmap carries as much part as character -- so a region a
     * little smaller than the taught one is a materially different picture of
     * the same letter. Measured on this part: 30 px shorter took the match
     * from 1.00 to 0.35.
     *
     * A tenth is the tolerance. It is not a measured limit, and it is
     * deliberately loose: this exists to name a cause, not to refuse a frame.
     * Nothing here changes the verdict.
     */
    /*
     * The region warning belongs to the path that still suffers from drift.
     *
     * Searching does not: the character is found wherever it sits, so a region
     * drawn larger or elsewhere is fine and saying "REGION MOVED" next to a
     * 0.99 match is simply wrong. It is attached below only where the search
     * found nothing and the old segment-then-classify path takes over, where
     * the box really does have to match.
     *
     * One thing searching does need, and it is the opposite of the old
     * advice: the region must be BIGGER than the taught character. A region
     * smaller than the template leaves nowhere to search, and that is said
     * where it happens.
     */
    QString regionNote;
    if (m_params.readerMode != VerifyReaderMode::Line
        && m_taughtRoi.width > 0 && !patchBgr.empty()) {
        const double dw = std::abs(patchBgr.cols - m_taughtRoi.width)
                        / double(m_taughtRoi.width);
        const double dh = std::abs(patchBgr.rows - m_taughtRoi.height)
                        / double(m_taughtRoi.height);
        const bool tooSmall = patchBgr.cols < m_taughtRoi.width
                           || patchBgr.rows < m_taughtRoi.height;
        if (tooSmall) {
            out.regionWarning = QStringLiteral(
                "REGION TOO SMALL: %1x%2, the character was taught at %3x%4")
                    .arg(patchBgr.cols).arg(patchBgr.rows)
                    .arg(m_taughtRoi.width).arg(m_taughtRoi.height);
            regionNote = QStringLiteral(
                "  REGION TOO SMALL: this reads a %1x%2 region and the "
                "character was taught at %3x%4. The taught character is "
                "searched for INSIDE the region, so the region has to be "
                "BIGGER than it -- draw it generously round the marking and "
                "the position stops mattering.")
                .arg(patchBgr.cols).arg(patchBgr.rows)
                .arg(m_taughtRoi.width).arg(m_taughtRoi.height);
        } else if (dw > 0.10 || dh > 0.10) {
            out.regionWarning =
                QStringLiteral("REGION MOVED: reading %1x%2, taught at %3x%4")
                    .arg(patchBgr.cols).arg(patchBgr.rows)
                    .arg(m_taughtRoi.width).arg(m_taughtRoi.height);
            regionNote = QStringLiteral(
                "  REGION MOVED: this reads a %1x%2 region, but the characters "
                "were taught at %3x%4 (at %5,%6 in the frame). Measured on "
                "this marking, 10 px of drift halves recognition and 25 px "
                "leaves almost none -- the taught font is matched as a "
                "picture, so a region of a different size is a different "
                "picture of the same character. Set the region back to "
                "%3x%4, or delete the library and teach again at this one.")
                .arg(patchBgr.cols).arg(patchBgr.rows)
                .arg(m_taughtRoi.width).arg(m_taughtRoi.height)
                .arg(m_taughtRoi.x).arg(m_taughtRoi.y);
        }
    }

    /*
     * ---- THE TAUGHT FONT: find the characters, do not frame them ----------
     *
     * Where a font library exists and the recipe reads character by character,
     * the taught crops are searched for INSIDE the region rather than the
     * region being cut up and the pieces identified.
     *
     * The old ordering -- group rows, segment cells, classify each -- needs
     * the marking separated from the part before anything can be named, and on
     * a one-pixel etch in polished steel it cannot be: measured on this
     * project's crops the ink mask covered 100% of the region. The stored
     * glyph was then as much part as character, so the match depended on the
     * operator re-drawing the same box. Measured on a real part, 10 px of
     * drift halved recognition and 25 px left almost none, which is not a
     * tolerance anybody can work to.
     *
     * Searching needs no segmentation and no separation. Measured on the same
     * part with the region drawn deliberately badly -- as taught, much bigger,
     * bigger and shifted, three times the area -- the character was found and
     * named at 0.985 every time, at the right place. The region only has to
     * CONTAIN the character.
     *
     * It falls through to the old path when nothing is found, so a region
     * drawn smaller than the character, or a part carrying something untaught,
     * still gets the line reader's opinion and the refusal that follows from
     * it.
     */
    if (m_params.readerMode == VerifyReaderMode::Char && m_library
        && m_library->size() > 0) {
        cv::Mat patchGrey = patchBgr;
        if (patchGrey.channels() != 1)
            cv::cvtColor(patchGrey, patchGrey, cv::COLOR_BGR2GRAY);

        glyphsearch::Params gs;
        gs.minScore = m_params.limits.minClassifierConfidence > 0
                          ? m_params.limits.minClassifierConfidence
                          : gs.minScore;
        const auto tSearch = std::chrono::steady_clock::now();
        const std::vector<glyphsearch::Hit> hits =
            glyphsearch::find(patchGrey, *m_library, gs);
        out.classifyMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tSearch).count();
        out.totalMs = out.classifyMs;

        if (!hits.empty()) {
            out.characterReading = QString::fromStdString(glyphsearch::textOf(hits));
            out.detectionMode = QStringLiteral("SEARCH");
            out.readerMode = QStringLiteral("CHAR");
            out.regions = 1;

            double total = 0;
            cv::Rect span = hits.front().box;
            for (const glyphsearch::Hit &h : hits) {
                span |= h.box;
                total += h.score;
                VerifyCharacter ch;
                ch.label = QString::fromStdString(h.label);
                ch.recognised = ch.label;
                ch.recognisedScore = h.score;
                ch.recognisedRunnerUp = QString::fromStdString(h.runnerUp);
                ch.classifierLabel = ch.label;
                ch.classifierRunnerUp = ch.recognisedRunnerUp;
                ch.classifierConfidence = h.score;
                ch.classifierMargin = h.score - h.runnerUpScore;
                ch.posterior = h.score;
                ch.margin = ch.classifierMargin;
                ch.ok = false;
                ch.reason = QStringLiteral("NOT_VERIFIED");
                ch.source = QStringLiteral("search");
                ch.box = h.box;
                out.characters.push_back(ch);
            }
            out.chosenRow = span;
            out.scoredCharacters = int(hits.size());
            out.meanScore = total / double(hits.size());
            out.chosenBecause =
                QStringLiteral("found %1 taught character(s) in the region")
                    .arg(hits.size());
            /* Found it, so the region did its job however it was drawn. */
            out.regionWarning.clear();

            if (m_params.mayProduceVerdict() && !judgeReadsInk(m_params.judge)) {
                QStringList refs;
                for (const std::string &ref : references)
                    refs.append(QString::fromStdString(ref));
                readingjudge::Outcome o;
                switch (m_params.judge) {
                case VerifyJudge::CharacterCount:
                    o = readingjudge::byCount(out.readingText(), m_params.minCount,
                                              m_params.maxCount);
                    break;
                case VerifyJudge::ReferenceString:
                    o = readingjudge::byReference(out.readingText(), refs);
                    break;
                case VerifyJudge::CharacterScore:
                    o = readingjudge::byScore(out.readingText(), out.meanScore,
                                              m_params.minScore, 0);
                    break;
                default:
                    break;
                }
                out.haveVerdict = true;
                out.pass = o.pass;
                out.reason = o.reason;
                out.detail = o.detail + QStringLiteral("  Checked: ") + o.checked + ".";
                if (!o.matched.isEmpty()) out.matchedReference = o.matched;
            } else {
                /*
                 * The characters were FOUND, and the recipe still cannot
                 * conclude. Say which setting is in the way.
                 *
                 * "Not asked to conclude" is true and useless: an operator
                 * looking at a correctly located character reads it as the
                 * tool failing. The two cases are different and both are
                 * fixable in one click, so both are named.
                 */
                out.reason = QStringLiteral("NOT_VERIFIED");
                const QString found =
                    QStringLiteral("Found and read \"%1\" at %2. ")
                        .arg(out.characterReading).arg(out.meanScore, 0, 'f', 2);
                if (m_params.judge == VerifyJudge::EvaluateOnly)
                    out.detail = found + QStringLiteral(
                        "This recipe's Judge is \"Evaluate only\", which reads "
                        "and measures and never concludes. Set Judge to "
                        "\"Reading matches a reference string\" or \"Mean "
                        "character score\" for an OK/NG.") + regionNote;
                else if (judgeReadsInk(m_params.judge))
                    out.detail = found + QStringLiteral(
                        "This recipe's Judge is \"Verify string (character by "
                        "character)\", which judges the INK and needs a "
                        "calibration from %1 placements -- this one has %2. "
                        "The reading above needs no calibration: set Judge to "
                        "\"Reading matches a reference string\" to check it "
                        "against what the part should say, or \"Mean character "
                        "score\" to pass on the match score alone.")
                        .arg(m_params.minPresentations)
                        .arg(m_params.presentations) + regionNote;
                else
                    out.detail = found + QStringLiteral(
                        "This recipe was not asked to conclude.");
            }
            return out;
        }
    }

    const readpipe::Result r =
        readpipe::run(*m_engine, patchBgr, cv::Rect(), references, rp);

    out.regions = int(r.boxes.size());
    out.detectMs = r.timing.detectMs;
    out.groupMs = r.timing.groupMs;
    out.recogniseMs = r.timing.recogniseMs;
    out.alignMs = r.timing.alignMs;
    out.evidenceMs = r.timing.evidenceMs;
    out.segmentMs = r.timing.segmentMs;
    out.classifyMs = r.timing.classifyMs;
    out.totalMs = r.timing.totalMs;
    out.reason = QString::fromLatin1(verify::reasonName(r.reason));
    out.detail = QString::fromStdString(r.detail);
    out.chosenBecause = QString::fromStdString(r.chosenBecause);

    if (!r.ok || r.chosen < 0 || r.chosen >= int(r.candidates.size())) {
        /*
         * Nothing was read.
         *
         * For the judges that read the TEXT that is still an answer, and a
         * definite one: a part that reads as nothing does not carry the
         * reference string, does not carry the right number of characters,
         * and has no confidence to meet. Reporting "EVALUATION, no verdict"
         * here told the operator the tool had declined to judge while the
         * feature failed the part anyway -- two different stories about the
         * same frame, which is how a real refusal gets mistaken for a bug.
         *
         * The reading pipeline's own explanation is kept in `detail`, because
         * it is the thing that says what to do -- most often that the marking
         * is a single character and the run mode should be BYPASS.
         */
        if (m_params.mayProduceVerdict() && !judgeReadsInk(m_params.judge)) {
            out.haveVerdict = true;
            out.pass = false;
            out.reason = QStringLiteral("NOTHING_READ");
            out.detail = out.detail.isEmpty()
                ? QStringLiteral("Nothing was read from the part.")
                : out.detail;
        }
        return out;   /* the refusal IS the result, and it travels out intact */
    }

    const readpipe::Candidate &c = r.candidates[size_t(r.chosen)];
    out.reading = QString::fromStdString(c.text);
    out.characterReading = QString::fromStdString(c.charText);
    out.chosenRow = c.crop;
    out.readersCompared = c.readersCompared;
    out.readersAgree = c.readersAgree;
    out.readerDisagreement = QString::fromStdString(c.readerDisagreement);
    out.formatChecked = c.formatChecked;
    out.formatOk = !c.formatChecked || c.formatCheck.ok;
    if (c.formatChecked)
        out.formatDetail = QString::fromStdString(c.formatCheck.summary());
    if (c.matchedReference >= 0 && size_t(c.matchedReference) < references.size())
        out.matchedReference =
            QString::fromStdString(references[size_t(c.matchedReference)]);

    /* Per character, whether or not a verdict was reached. */
    for (size_t i = 0; i < r.verdict.chars.size(); ++i) {
        const verify::CharVerdict &cv = r.verdict.chars[i];
        VerifyCharacter ch;
        ch.label = QString::fromStdString(cv.label);
        ch.ok = cv.ok;
        ch.reason = QString::fromLatin1(verify::reasonName(cv.reason));
        ch.source = QString::fromLatin1(verify::sourceName(cv.source));
        ch.posterior = cv.posterior;
        ch.margin = cv.margin;
        ch.inkRatio = cv.inkRatio;
        ch.contrastRatio = cv.contrastRatio;
        ch.strokeRatio = cv.strokeRatio;
        ch.widthRatio = cv.widthRatio;
        ch.classifierLabel = QString::fromStdString(cv.classifierLabel);
        ch.classifierRunnerUp = QString::fromStdString(cv.classifierRunnerUp);
        ch.classifierConfidence = cv.classifierConfidence;
        ch.classifierMargin = cv.classifierMargin;
        ch.classifierThinlyTaught = cv.classifierThinlyTaught;
        if (i < c.glyphs.glyphs.size() && c.glyphs.glyphs[i].found)
            ch.box = c.glyphs.glyphs[i].box + c.crop.tl();

        /*
         * What was READ at this position, next to what was expected.
         *
         * `chars` is indexed by the EXPECTED string and `readChars` by the
         * reading, so position i means the same thing in both only while the
         * two are the same length. When a character is missing or an extra one
         * appeared they are not, and there is no honest position-to-position
         * mapping left -- so the field is left empty and the overlay shows
         * nothing rather than naming a character that was read somewhere else.
         */
        if (r.verdict.chars.size() == c.readChars.size()) {
            const readpipe::Candidate::ReadChar &read = c.readChars[i];
            ch.recognised = QString::fromStdString(read.label);
            ch.recognisedScore = read.score;
            ch.recognisedRunnerUp = QString::fromStdString(read.runnerUp);
        }
        out.characters.push_back(ch);
    }
    /*
     * With no reference there is no expected character, so there is no
     * evidence -- but the recogniser still said where it saw each character,
     * and that is what an operator looking at a new part needs. Marked
     * NOT_VERIFIED so nothing can colour it as a pass.
     */
    if (out.characters.empty()) {
        /*
         * The TAUGHT classifier's reading, where the character path ran.
         *
         * This is the case an operator is in when the part may carry any of
         * the characters they taught and there is no string to expect -- a
         * single stamped letter that is an A on one part and an N on the next.
         * What they need to see is which character the LIBRARY says it is and
         * how sure it is, so the classifier's own per-cell opinion is what
         * travels out, not the line recogniser's.
         *
         * An UNKNOWN cell keeps its box and is named as such. It is the single
         * most useful thing this mode reports: nothing taught looks like what
         * is on this part.
         */
        if (!c.cellLabels.empty() && c.cells.cells.size() == c.cellLabels.size()) {
            for (size_t k = 0; k < c.cellLabels.size(); ++k) {
                const charclass::Prediction &pr = c.cellLabels[k];
                VerifyCharacter ch;
                ch.label = pr.decided ? QString::fromStdString(pr.label)
                                      : QStringLiteral("?");
                ch.recognised = ch.label;
                ch.recognisedScore = pr.confidence;
                ch.recognisedRunnerUp = QString::fromStdString(pr.runnerUp);
                ch.classifierLabel = QString::fromStdString(pr.label);
                ch.classifierRunnerUp = QString::fromStdString(pr.runnerUp);
                ch.classifierConfidence = pr.confidence;
                ch.classifierMargin = pr.margin;
                ch.classifierThinlyTaught = pr.thinlyTaught;
                ch.ok = false;
                ch.reason = pr.decided ? QStringLiteral("NOT_VERIFIED")
                                       : QStringLiteral("CLASSIFIER_UNKNOWN");
                ch.source = QStringLiteral("classifier");
                ch.posterior = pr.confidence;
                ch.margin = pr.margin;
                ch.box = c.cells.cells[k].box + c.crop.tl();
                out.characters.push_back(ch);
            }
        } else {
            for (const readpipe::Candidate::ReadChar &read : c.readChars) {
                VerifyCharacter ch;
                ch.label = QString::fromStdString(read.label);
                /* Nothing was expected here, so the reading is all there is. */
                ch.recognised = ch.label;
                ch.recognisedScore = read.score;
                ch.recognisedRunnerUp = QString::fromStdString(read.runnerUp);
                ch.ok = false;
                ch.reason = QStringLiteral("NOT_VERIFIED");
                ch.source = QStringLiteral("reading");
                ch.posterior = read.score;
                ch.margin = read.score - read.runnerUpScore;
                ch.box = read.box;
                out.characters.push_back(ch);
            }
        }
    }

    /*
     * The confidence the score judge stands on.
     *
     * Over the taught classifier's cells where it ran, because in
     * character-by-character mode that is the thing doing the recognising. An
     * UNKNOWN contributes a zero rather than being skipped: skipping it would
     * let a row of one readable character and three the library cannot name
     * average out to a confident read.
     */
    if (!c.cellLabels.empty()) {
        double total = 0;
        for (const charclass::Prediction &pr : c.cellLabels) {
            total += pr.decided ? pr.confidence : 0.0;
            if (!pr.decided) ++out.unknownCharacters;
        }
        out.scoredCharacters = int(c.cellLabels.size());
        out.meanScore = total / double(c.cellLabels.size());
    } else {
        out.meanScore = c.conf;
        out.scoredCharacters = int(out.readingText().size());
    }

    /*
     * Whether any of this counts as a verdict. Asked of the recipe, in one
     * place, so it cannot be answered differently elsewhere.
     */
    const bool mayConclude = m_params.mayProduceVerdict();

    /*
     * The three judges that read the text rather than the ink.
     *
     * They answer from the reading alone, so they conclude without a font
     * library or a calibration -- and they see correspondingly less. Each
     * records what it actually checked, and that line travels into the detail
     * so a PASS from here can never be read as a verified character.
     */
    if (mayConclude && !judgeReadsInk(m_params.judge)) {
        QStringList refs;
        for (const std::string &ref : references)
            refs.append(QString::fromStdString(ref));

        readingjudge::Outcome o;
        switch (m_params.judge) {
        case VerifyJudge::CharacterCount:
            o = readingjudge::byCount(out.readingText(), m_params.minCount,
                                      m_params.maxCount);
            break;
        case VerifyJudge::ReferenceString:
            o = readingjudge::byReference(out.readingText(), refs);
            break;
        case VerifyJudge::CharacterScore:
            o = readingjudge::byScore(out.readingText(), out.meanScore,
                                      m_params.minScore, out.unknownCharacters);
            break;
        default:
            break;
        }
        out.haveVerdict = true;
        out.pass = o.pass;
        out.reason = o.reason;
        out.detail = o.detail + QStringLiteral("  Checked: ") + o.checked + "."
                   + regionNote;
        out.failedAt = -1;
        if (!o.matched.isEmpty()) out.matchedReference = o.matched;

        /*
         * The characters stay marked NOT_VERIFIED. They were read, and not one
         * of them was checked against anything -- colouring them as passed
         * because the string matched would claim evidence that was never
         * gathered.
         */
        return out;
    }

    const bool shapeOnly = !mayConclude && m_params.mayShowVerdictShape();
    out.experiment = shapeOnly;
    out.haveVerdict = (mayConclude || shapeOnly) && r.haveVerdict;
    if (out.haveVerdict) {
        out.pass = r.verdict.pass;
        out.failedAt = r.verdict.failedAt;
        out.reason = QString::fromLatin1(verify::reasonName(r.verdict.reason));
        out.detail = QString::fromStdString(r.verdict.summary());
    } else if (m_params.judge != VerifyJudge::VerifyString) {
        out.detail = QStringLiteral("Evaluate only: this feature was asked to read "
                                    "and measure, not to conclude.");
    } else if (!m_params.calibrated) {
        out.detail = QStringLiteral(
            "This recipe is not calibrated, so no verdict is possible. Teach the "
            "characters from good parts in the Teach tab; the limits are set by "
            "themselves after Store once enough placements are taught.");
    }
    return out;
}

void VerifyTool::drawOverlay(cv::Mat &overlay, const VerifyToolResult &result,
                             const ToFrame &toFrame) const
{
    if (overlay.empty() || !m_params.drawOverlay || !toFrame) return;

    const cv::Scalar kOk(0, 200, 0), kBad(0, 0, 220), kWarn(0, 180, 255),
                     kRead(235, 99, 37), kGrey(150, 150, 150);
    const cv::Scalar outline = !result.haveVerdict ? kGrey
                             : result.pass ? kOk : kBad;

    /*
     * A box in patch coordinates becomes a QUAD in the frame, because the
     * patch was rectified and going back turns it. Drawing an upright
     * rectangle at a translated corner put the boxes beside the marking,
     * skewing further the more the ROI was rotated.
     */
    const auto quadOf = [&toFrame](const cv::Rect &box) {
        return std::vector<cv::Point>{
            toFrame(cv::Point2f(float(box.x), float(box.y))),
            toFrame(cv::Point2f(float(box.x + box.width), float(box.y))),
            toFrame(cv::Point2f(float(box.x + box.width),
                                float(box.y + box.height))),
            toFrame(cv::Point2f(float(box.x), float(box.y + box.height))),
        };
    };
    const auto drawQuad = [&overlay](const std::vector<cv::Point> &q,
                                     const cv::Scalar &colour, int thickness) {
        cv::polylines(overlay, q, true, colour, thickness, cv::LINE_AA);
    };
    /* Text sits above the quad's highest corner, upright: a label rotated with
     * the part is harder to read than one that is simply near it. */
    const auto labelAt = [](const std::vector<cv::Point> &q) {
        cv::Point at = q.front();
        for (const cv::Point &p : q)
            if (p.y < at.y || (p.y == at.y && p.x < at.x)) at = p;
        return cv::Point(at.x, std::max(12, at.y - 4));
    };

    if (result.chosenRow.width > 0)
        drawQuad(quadOf(result.chosenRow), outline, 1);

    if (m_params.showCharacterBoxes) {
        const VerifyCharacter *previous = nullptr;
        int labelIndex = 0;   // VisionInspectionWizard: alternates the score labels' level
        for (const VerifyCharacter &ch : result.characters) {
            const bool missing = ch.box.width <= 0;
            const cv::Scalar colour =
                  ch.reason == QStringLiteral("NOT_VERIFIED") ? kRead
                : missing ? kBad
                : ch.ok ? kOk
                : ch.reason == QStringLiteral("LOW_CONFIDENCE") ? kWarn : kBad;

            if (missing) {
                /*
                 * Nothing was found where this character belongs. Drawn as a
                 * hollow cell after the last character that was found: drawing
                 * nothing would make the most serious failure the least
                 * visible thing on the overlay.
                 */
                if (!previous || previous->box.width <= 0) continue;
                const cv::Rect cell(previous->box.x + previous->box.width + 2,
                                    previous->box.y, previous->box.width,
                                    previous->box.height);
                const std::vector<cv::Point> q = quadOf(cell);
                drawQuad(q, kBad, 1);
                cv::putText(overlay, ch.label.toStdString(), labelAt(q),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, kBad, 1, cv::LINE_AA);
                continue;
            }

            const std::vector<cv::Point> q = quadOf(ch.box);
            drawQuad(q, colour, 2);
            /*
             * What the RECOGNISER read, because that is what an operator is
             * looking at the part to check. Where it differs from what the
             * recipe expected, both are shown as "expected>read": on a
             * mismatch the expected character alone says a position failed but
             * not what is actually stamped there.
             */
            /* VisionInspectionWizard: the line reader's own score for the
             * character when it named it (the value the measurement table
             * shows), otherwise the classifier's / the posterior. */
            const double score = ch.recognisedScore > 0 ? ch.recognisedScore
                               : ch.classifierConfidence > 0
                               ? ch.classifierConfidence : ch.posterior;
            std::string shown;
            if (ch.recognised.isEmpty())
                shown = ch.label.toStdString();
            else if (ch.recognised == ch.label)
                shown = ch.recognised.toStdString();
            else
                shown = ch.label.toStdString() + ">" + ch.recognised.toStdString();
            /*
             * VisionInspectionWizard: readable labels. The character ABOVE its
             * box and its score BELOW, each in bright text on a dark backing,
             * sized to the character -- small coloured text straight on bright
             * metal could not be read, and "A 0.99" beside each glyph overlapped
             * its neighbours.
             */
            {
                cv::Rect bb = cv::boundingRect(q);
                const double scale = std::max(0.45, std::min(1.1, bb.height / 55.0));
                const int thick = scale > 0.8 ? 2 : 1;
                // `fit`: shrink the text to the character's width (scores are
                // wider than a narrow glyph); `drop`: extra offset below.
                const auto tag = [&](const std::string &text, bool above, double s,
                                     bool fit, int drop, const cv::Scalar &ink) {
                    int base = 0, th = s > 0.8 ? 2 : 1;
                    cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, s, th, &base);
                    if (fit && ts.width > bb.width + 4) {
                        s = std::max(0.33, s * double(bb.width + 4) / ts.width);
                        th = 1;
                        ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, s, th, &base);
                    }
                    const int x = bb.x + (bb.width - ts.width) / 2;
                    const int y = above ? bb.y - 5 : bb.y + bb.height + ts.height + 5 + drop;
                    cv::rectangle(overlay, cv::Rect(x - 2, y - ts.height - 2,
                                                    ts.width + 4, ts.height + base + 3),
                                  cv::Scalar(20, 20, 20), cv::FILLED);
                    cv::putText(overlay, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                                s, ink, th, cv::LINE_AA);
                };
                Q_UNUSED(thick);
                tag(shown, true, scale, false, 0, cv::Scalar(0, 235, 255));            // yellow
                // Scores alternate between two levels so neighbours never touch.
                const int level = labelIndex++ % 2;
                const int scoreDrop = level ? int(std::lround(18 * scale)) : 0;
                tag(cv::format("%.0f%%", score * 100.0), false, 0.62 * scale, true, scoreDrop,
                    ch.ok || ch.reason == QStringLiteral("NOT_VERIFIED")
                        ? cv::Scalar(255, 255, 255) : cv::Scalar(80, 80, 255));        // white / red
            }
            if (!ch.ok && ch.reason != QStringLiteral("NOT_VERIFIED")) {
                cv::Point below = q.front();
                for (const cv::Point &pt : q) if (pt.y > below.y) below = pt;
                cv::putText(overlay, ch.reason.toStdString(),
                            cv::Point(below.x, below.y + 12),
                            cv::FONT_HERSHEY_SIMPLEX, 0.32, colour, 1, cv::LINE_AA);
            }
            previous = &ch;
        }
    }

    const cv::Point head = result.chosenRow.width > 0
        ? labelAt(quadOf(result.chosenRow))
        : toFrame(cv::Point2f(0.f, 0.f));
    {
        /* VisionInspectionWizard: above the character labels when they are
         * drawn (they sit just over the row), on a dark backing. */
        const int lift = m_params.showCharacterBoxes && !result.characters.empty() ? 34 : 0;
        const std::string text = result.headline().toStdString();
        const cv::Point at(std::max(0, head.x), std::max(16, head.y - 10 - lift));
        int base = 0;
        const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 2, &base);
        cv::rectangle(overlay, cv::Rect(at.x - 3, at.y - ts.height - 3, ts.width + 6, ts.height + base + 5),
                      cv::Scalar(20, 20, 20), cv::FILLED);
        cv::putText(overlay, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.5, outline, 2, cv::LINE_AA);
    }
    if (!result.regionWarning.isEmpty())
        cv::putText(overlay, result.regionWarning.toStdString(),
                    cv::Point(std::max(0, head.x), head.y + 14),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, kBad, 2, cv::LINE_AA);
    if (result.readersCompared && !result.readersAgree)
        cv::putText(overlay, "READERS DISAGREE",
                    cv::Point(std::max(0, head.x), head.y + 18),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, kBad, 2, cv::LINE_AA);
}

#include "FontLibrary.h"

#include "Exemplars.h"

#include <opencv2/core/utils/filesystem.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace fontlib {

const char *addResultName(AddResult r)
{
    switch (r) {
    case AddResult::Added:         return "ADDED";
    case AddResult::NearDuplicate: return "NEAR_DUPLICATE";
    case AddResult::Incomplete:    return "INCOMPLETE_PROVENANCE";
    case AddResult::Unusable:      return "UNUSABLE_CROP";
    case AddResult::Full:          return "LIBRARY_FULL";
    }
    return "?";
}

std::vector<std::string> Census::singlePresentationLabels() const
{
    std::vector<std::string> out;
    for (const auto &kv : presentationsPerLabel)
        if (kv.second <= 1) out.push_back(kv.first);
    return out;
}

namespace {

/*
 * Correlation between two crops at a common size, used only to spot a crop
 * that is the same placement as one already stored.
 *
 * Normalised and resized rather than aligned: this is a duplicate test, not a
 * recognition test, and two crops of the same placement are already aligned.
 */
double correlationOf(const cv::Mat &a, const cv::Mat &b)
{
    if (a.empty() || b.empty()) return 0.0;
    cv::Mat x, y;
    cv::resize(a, x, cv::Size(exemplar::kPatchW, exemplar::kPatchH), 0, 0, cv::INTER_AREA);
    cv::resize(b, y, cv::Size(exemplar::kPatchW, exemplar::kPatchH), 0, 0, cv::INTER_AREA);
    x.convertTo(x, CV_32F);
    y.convertTo(y, CV_32F);
    cv::Scalar mx, sx, my, sy;
    cv::meanStdDev(x, mx, sx);
    cv::meanStdDev(y, my, sy);
    if (sx[0] < 1e-6 || sy[0] < 1e-6) return 0.0;
    x = (x - mx[0]) / sx[0];
    y = (y - my[0]) / sy[0];
    return cv::mean(x.mul(y))[0];
}

/* A short, stable name for a crop, so the stored file can be found again. */
std::string shortHash(const cv::Mat &m, const std::string &salt)
{
    unsigned long long h = 1469598103934665603ULL;
    auto eat = [&](unsigned char c) { h ^= c; h *= 1099511628211ULL; };
    for (char c : salt) eat(static_cast<unsigned char>(c));
    if (!m.empty()) {
        cv::Mat small;
        cv::resize(m, small, cv::Size(16, 16), 0, 0, cv::INTER_AREA);
        for (int y = 0; y < small.rows; ++y)
            for (int x = 0; x < small.cols; ++x) eat(small.at<uchar>(y, x));
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", h);
    return buf;
}

/* A label as a directory name. '/' and '.' are legal characters on a part. */
std::string labelDir(const std::string &label)
{
    std::string out;
    for (char c : label) {
        if (std::isalnum(static_cast<unsigned char>(c))) out += c;
        else out += cv::format("_%02x", static_cast<unsigned char>(c));
    }
    return out.empty() ? "_" : out;
}

std::string jsonEscape(const std::string &s)
{
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

/* A one-field reader, enough for the flat records written below. */
std::string jsonField(const std::string &line, const std::string &key)
{
    const std::string k = "\"" + key + "\":";
    const size_t at = line.find(k);
    if (at == std::string::npos) return std::string();
    size_t i = at + k.size();
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    if (i < line.size() && line[i] == '"') {
        ++i;
        std::string out;
        while (i < line.size() && line[i] != '"') {
            if (line[i] == '\\' && i + 1 < line.size()) {
                ++i;
                out += (line[i] == 'n') ? '\n' : line[i];
            } else out += line[i];
            ++i;
        }
        return out;
    }
    std::string out;
    while (i < line.size() && line[i] != ',' && line[i] != '}') out += line[i++];
    return out;
}

} // namespace

AddResult Library::add(const Glyph &g, std::string *why)
{
    auto fail = [&](AddResult r, const std::string &msg) {
        if (why) *why = msg;
        return r;
    };

    if (int(m_glyphs.size()) >= kMaxGlyphs)
        return fail(AddResult::Full,
                    cv::format("the library already holds %d glyphs", kMaxGlyphs));
    if (g.label.empty() || g.grey.empty() || g.grey.cols < 3 || g.grey.rows < 3)
        return fail(AddResult::Unusable, "the crop is empty or smaller than a character");
    if (!g.prov.complete())
        return fail(AddResult::Incomplete,
                    "a taught character needs a source frame, a presentation, a "
                    "session, an operator and a timestamp: an unattributed label "
                    "cannot be audited later");

    /*
     * A crop that is the same placement as one already stored under this label
     * is not a second presentation. It is refused rather than silently stored,
     * because the number this inflates -- independent presentations -- is the
     * one the false-FAIL floor is computed from.
     */
    for (const Glyph &have : m_glyphs) {
        if (have.label != g.label) continue;
        if (have.prov.presentationId != g.prov.presentationId) continue;
        if (correlationOf(have.grey, g.grey) >= kDuplicateCorrelation) {
            ++m_nearDuplicatesRejected;
            return fail(AddResult::NearDuplicate,
                        cv::format("this crop is the same placement as one already "
                                   "taught for '%s' (correlation >= %.2f); re-present "
                                   "the part rather than photographing it again",
                                   g.label.c_str(), kDuplicateCorrelation));
        }
    }

    m_glyphs.push_back(g);
    if (why) *why = "added";
    return AddResult::Added;
}

bool Library::eraseAt(int index)
{
    if (index < 0 || index >= int(m_glyphs.size())) return false;
    m_glyphs.erase(m_glyphs.begin() + index);
    return true;
}

int Library::eraseLabel(const std::string &label)
{
    const size_t before = m_glyphs.size();
    m_glyphs.erase(std::remove_if(m_glyphs.begin(), m_glyphs.end(),
                                  [&](const Glyph &g) { return g.label == label; }),
                   m_glyphs.end());
    return int(before - m_glyphs.size());
}

std::vector<std::string> Library::labels() const
{
    std::set<std::string> s;
    for (const Glyph &g : m_glyphs) s.insert(g.label);
    return { s.begin(), s.end() };
}

Census Library::census() const
{
    Census c;
    c.glyphs = int(m_glyphs.size());
    c.nearDuplicatesRejected = m_nearDuplicatesRejected;
    std::set<std::string> pres, sess, measuredPres, regions;
    std::map<std::string, std::set<std::string>> presPerLabel;
    for (const Glyph &g : m_glyphs) {
        ++c.perLabel[g.label];
        pres.insert(g.prov.presentationId);
        sess.insert(g.prov.session);
        presPerLabel[g.label].insert(g.prov.presentationId);
        if (g.addedFromFailure) ++c.fromFailures;
        if (g.prov.haveRoi()) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%d,%d,%d,%d", g.prov.roiX,
                          g.prov.roiY, g.prov.roiW, g.prov.roiH);
            regions.insert(buf);
        }
        /*
         * "Measured" means a crop calibration can USE. A crop whose four
         * ratios are all exactly 1.000 was a row of one character divided by
         * itself: the flag is set, but there is no measurement behind it and
         * calibration drops it. Counting those here would tell an operator
         * they had 26 measured crops and then refuse to calibrate from any of
         * them, which reads as a malfunction rather than as the plain fact
         * that nothing was measured.
         */
        const bool degenerate = g.inkRatio == 1.0 && g.contrastRatio == 1.0
                             && g.strokeRatio == 1.0 && g.widthRatio == 1.0;
        if (g.measured && !degenerate) {
            ++c.measuredGlyphs;
            measuredPres.insert(g.prov.presentationId);
        } else if (g.measured) {
            ++c.degenerateGlyphs;
        }
    }
    c.distinctRegions = int(regions.size());
    /* The commonest taught region, which is the one a recipe should be run
     * at. Ties go to whichever the map yields first; a library with a tie has
     * bigger problems and distinctRegions already says so. */
    {
        std::map<std::string, int> tally;
        const fontlib::Glyph *example = nullptr;
        for (const Glyph &g : m_glyphs) {
            if (!g.prov.haveRoi()) continue;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%d,%d,%d,%d", g.prov.roiX,
                          g.prov.roiY, g.prov.roiW, g.prov.roiH);
            if (++tally[buf] == 1 && !example) example = &g;
        }
        int best = 0;
        for (const Glyph &g : m_glyphs) {
            if (!g.prov.haveRoi()) continue;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%d,%d,%d,%d", g.prov.roiX,
                          g.prov.roiY, g.prov.roiW, g.prov.roiH);
            const int n = tally[buf];
            if (n > best) {
                best = n;
                c.roiX = g.prov.roiX; c.roiY = g.prov.roiY;
                c.roiW = g.prov.roiW; c.roiH = g.prov.roiH;
            }
        }
    }
    c.measuredPresentations = int(measuredPres.size());
    c.labels = int(c.perLabel.size());
    c.presentations = int(pres.size());
    c.sessions = int(sess.size());
    for (const auto &kv : presPerLabel)
        c.presentationsPerLabel[kv.first] = int(kv.second.size());
    return c;
}

bool Library::buildExemplarBank(const std::string &path) const
{
    exemplar::Bank bank;
    int added = 0;
    for (const Glyph &g : m_glyphs) {
        const exemplar::Sample s = exemplar::makeSample(g.grey, g.ink);
        if (!s.ok) continue;
        bank.add(g.label, s);
        ++added;
    }
    if (added == 0) return false;
    bank.finalise();
    return bank.save(path);
}

std::string Library::contentHash() const
{
    /*
     * Over the labels, the provenance and the pixels, in a stable order. A
     * calibration is bound to this, so it must change whenever the set the
     * calibration was computed from changes -- including a glyph being
     * removed, which is the case an "add only" counter would miss.
     */
    std::vector<std::string> keys;
    for (const Glyph &g : m_glyphs)
        keys.push_back(g.label + "|" + g.prov.presentationId + "|" + g.prov.sourceFrame
                       + "|" + shortHash(g.grey, g.label));
    std::sort(keys.begin(), keys.end());
    std::string all;
    for (const std::string &k : keys) { all += k; all += ';'; }
    return shortHash(cv::Mat(), all);
}

bool Library::save(const std::string &dir) const
{
    if (!cv::utils::fs::exists(dir) && !cv::utils::fs::createDirectories(dir))
        return false;
    std::ofstream idx(dir + "/library.json");
    if (!idx) return false;
    idx << "{\n  \"version\": 1,\n  \"content_hash\": \"" << contentHash() << "\",\n";
    idx << "  \"near_duplicates_rejected\": " << m_nearDuplicatesRejected << ",\n";
    idx << "  \"glyphs\": [\n";
    for (size_t i = 0; i < m_glyphs.size(); ++i) {
        const Glyph &g = m_glyphs[i];
        const std::string sub = labelDir(g.label);
        const std::string name = shortHash(g.grey, g.label + g.prov.presentationId);
        const std::string rel = sub + "/" + name;
        cv::utils::fs::createDirectories(dir + "/" + sub);
        cv::imwrite(dir + "/" + rel + ".png", g.grey);
        if (!g.ink.empty()) cv::imwrite(dir + "/" + rel + "_ink.png", g.ink);
        idx << "    {\"label\": \"" << jsonEscape(g.label) << "\""
            << ", \"file\": \"" << rel << "\""
            << ", \"source_frame\": \"" << jsonEscape(g.prov.sourceFrame) << "\""
            << ", \"presentation\": \"" << jsonEscape(g.prov.presentationId) << "\""
            << ", \"session\": \"" << jsonEscape(g.prov.session) << "\""
            << ", \"operator\": \"" << jsonEscape(g.prov.operatorName) << "\""
            << ", \"timestamp\": \"" << jsonEscape(g.prov.timestamp) << "\""
            << ", \"position\": " << g.prov.position
            << ", \"row_text\": \"" << jsonEscape(g.prov.rowText) << "\""
            << ", \"confusable_confirmed\": " << (g.confusableConfirmed ? "true" : "false")
            << ", \"confused_with\": \"" << jsonEscape(g.confusedWith) << "\""
            << ", \"added_from_failure\": " << (g.addedFromFailure ? "true" : "false")
            << ", \"measured\": " << (g.measured ? "true" : "false")
            << ", \"ink_ratio\": " << g.inkRatio
            << ", \"contrast_ratio\": " << g.contrastRatio
            << ", \"stroke_ratio\": " << g.strokeRatio
            << ", \"width_ratio\": " << g.widthRatio
            /* Appended keys. An older library simply has none of them, reads
             * back with zeroes, and is treated as carrying no absolutes. */
            << ", \"ink_abs\": " << g.inkAbs
            << ", \"contrast_abs\": " << g.contrastAbs
            << ", \"stroke_abs\": " << g.strokeAbs
            << ", \"width_abs\": " << g.widthAbs
            << ", \"row_cells\": " << g.rowCells
            << ", \"roi_x\": " << g.prov.roiX
            << ", \"roi_y\": " << g.prov.roiY
            << ", \"roi_w\": " << g.prov.roiW
            << ", \"roi_h\": " << g.prov.roiH
            << ", \"posterior\": " << g.posterior
            << ", \"margin\": " << g.margin
            << ", \"classifier_confidence\": " << g.classifierConfidence
            << ", \"classifier_margin\": " << g.classifierMargin
            << "}" << (i + 1 < m_glyphs.size() ? "," : "") << "\n";
    }
    idx << "  ]\n}\n";
    return idx.good();
}

bool Library::load(const std::string &dir)
{
    std::ifstream idx(dir + "/library.json");
    if (!idx) return false;
    m_glyphs.clear();
    m_nearDuplicatesRejected = 0;
    std::string line;
    while (std::getline(idx, line)) {
        if (line.find("\"near_duplicates_rejected\"") != std::string::npos)
            m_nearDuplicatesRejected = std::atoi(jsonField(line, "near_duplicates_rejected").c_str());
        if (line.find("\"label\":") == std::string::npos) continue;
        Glyph g;
        g.label = jsonField(line, "label");
        const std::string rel = jsonField(line, "file");
        g.grey = cv::imread(dir + "/" + rel + ".png", cv::IMREAD_GRAYSCALE);
        g.ink  = cv::imread(dir + "/" + rel + "_ink.png", cv::IMREAD_GRAYSCALE);
        g.prov.sourceFrame    = jsonField(line, "source_frame");
        g.prov.presentationId = jsonField(line, "presentation");
        g.prov.session        = jsonField(line, "session");
        g.prov.operatorName   = jsonField(line, "operator");
        g.prov.timestamp      = jsonField(line, "timestamp");
        g.prov.position       = std::atoi(jsonField(line, "position").c_str());
        g.prov.rowText        = jsonField(line, "row_text");
        g.confusableConfirmed = jsonField(line, "confusable_confirmed") == "true";
        g.confusedWith        = jsonField(line, "confused_with");
        g.addedFromFailure    = jsonField(line, "added_from_failure") == "true";
        g.measured            = jsonField(line, "measured") == "true";
        g.inkAbs              = std::atof(jsonField(line, "ink_abs").c_str());
        g.contrastAbs         = std::atof(jsonField(line, "contrast_abs").c_str());
        g.strokeAbs           = std::atof(jsonField(line, "stroke_abs").c_str());
        g.widthAbs            = std::atof(jsonField(line, "width_abs").c_str());
        g.rowCells            = std::atoi(jsonField(line, "row_cells").c_str());
        g.prov.roiX           = std::atoi(jsonField(line, "roi_x").c_str());
        g.prov.roiY           = std::atoi(jsonField(line, "roi_y").c_str());
        g.prov.roiW           = std::atoi(jsonField(line, "roi_w").c_str());
        g.prov.roiH           = std::atoi(jsonField(line, "roi_h").c_str());
        g.inkRatio            = std::atof(jsonField(line, "ink_ratio").c_str());
        g.contrastRatio       = std::atof(jsonField(line, "contrast_ratio").c_str());
        g.strokeRatio         = std::atof(jsonField(line, "stroke_ratio").c_str());
        g.widthRatio          = std::atof(jsonField(line, "width_ratio").c_str());
        g.posterior           = std::atof(jsonField(line, "posterior").c_str());
        g.margin              = std::atof(jsonField(line, "margin").c_str());
        g.classifierConfidence =
            std::atof(jsonField(line, "classifier_confidence").c_str());
        g.classifierMargin    = std::atof(jsonField(line, "classifier_margin").c_str());
        if (g.valid()) m_glyphs.push_back(g);
    }
    return true;
}

bool Library::exportTrainingData(const std::string &dir, double heldOutFraction,
                                 std::string *why) const
{
    if (m_glyphs.empty()) {
        if (why) *why = "the library is empty: NOT EVALUATED, nothing to export";
        return false;
    }
    /*
     * The split is by PRESENTATION. Splitting by glyph would put two crops of
     * the same placement on both sides, and the validation accuracy that came
     * back would be partly a memory test -- the same defect the frame-level
     * split guard exists to prevent one layer up.
     */
    std::vector<std::string> pres;
    for (const Glyph &g : m_glyphs) pres.push_back(g.prov.presentationId);
    std::sort(pres.begin(), pres.end());
    pres.erase(std::unique(pres.begin(), pres.end()), pres.end());
    if (pres.size() < 2) {
        if (why) *why = "every glyph comes from one presentation, so no split is "
                        "possible: a model validated on it would be scored against "
                        "its own training data";
        return false;
    }
    const size_t nHeld = std::max<size_t>(1, size_t(pres.size() * heldOutFraction));
    std::set<std::string> held(pres.begin(), pres.begin() + long(nHeld));

    cv::utils::fs::createDirectories(dir);
    std::ofstream csv(dir + "/labels.csv");
    if (!csv) { if (why) *why = "cannot write " + dir + "/labels.csv"; return false; }
    csv << "split,label,file,presentation,session,operator,source_frame\n";
    int wrote = 0;
    for (const Glyph &g : m_glyphs) {
        const std::string split = held.count(g.prov.presentationId) ? "held_out" : "development";
        const std::string sub = split + "/" + labelDir(g.label);
        cv::utils::fs::createDirectories(dir + "/" + sub);
        const std::string rel = sub + "/"
                              + shortHash(g.grey, g.label + g.prov.presentationId) + ".png";
        if (!cv::imwrite(dir + "/" + rel, g.grey)) continue;
        csv << split << ",\"" << jsonEscape(g.label) << "\"," << rel << ","
            << g.prov.presentationId << "," << g.prov.session << ","
            << g.prov.operatorName << "," << g.prov.sourceFrame << "\n";
        ++wrote;
    }
    if (why)
        *why = cv::format("%d crop(s) over %zu presentation(s); %zu presentation(s) "
                          "held out", wrote, pres.size(), held.size());
    return wrote > 0;
}

} // namespace fontlib

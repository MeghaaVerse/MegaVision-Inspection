#include "Exemplars.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace exemplar {

namespace {

/* Pearson correlation of two patches that are already zero-mean, unit-variance. */
double correlate(const cv::Mat &a, const cv::Mat &b)
{
    if (a.empty() || b.empty() || a.size() != b.size()) return 0.0;
    return a.dot(b) / double(a.total());
}

/*
 * Slide `tmpl` (kPatchW x kPatchH) over `padded` and return the best normalised
 * correlation, with where it was. This is what makes the comparison about shape
 * rather than about where the box edge happened to fall.
 */
double bestAlignment(const cv::Mat &padded, const cv::Mat &tmpl, int *dx, int *dy)
{
    if (padded.empty() || tmpl.empty()
        || padded.cols < tmpl.cols || padded.rows < tmpl.rows) return 0.0;
    cv::Mat res;
    cv::matchTemplate(padded, tmpl, res, cv::TM_CCOEFF_NORMED);
    double mn = 0, mx = 0; cv::Point mnL, mxL;
    cv::minMaxLoc(res, &mn, &mx, &mnL, &mxL);
    if (dx) *dx = mxL.x - kSlack;
    if (dy) *dy = mxL.y - kSlack;
    return mx;
}

cv::Mat centreOf(const cv::Mat &padded, int dx = 0, int dy = 0)
{
    const cv::Rect r(kSlack + dx, kSlack + dy, kPatchW, kPatchH);
    if (r.x < 0 || r.y < 0 || r.br().x > padded.cols || r.br().y > padded.rows)
        return cv::Mat();
    return padded(r);
}

double iou(const cv::Mat &a, const cv::Mat &b)
{
    if (a.empty() || b.empty() || a.size() != b.size()) return 0.0;
    cv::Mat i, u;
    cv::bitwise_and(a, b, i);
    cv::bitwise_or (a, b, u);
    const double un = cv::countNonZero(u);
    return un > 0 ? double(cv::countNonZero(i)) / un : 0.0;
}

} // namespace

Sample makeSample(const cv::Mat &greyCrop, const cv::Mat &inkCrop)
{
    Sample s;
    if (greyCrop.empty() || inkCrop.empty()) return s;
    if (greyCrop.cols < 2 || greyCrop.rows < 2) return s;

    cv::Mat g, k;
    const cv::Size padded(kPatchW + 2 * kSlack, kPatchH + 2 * kSlack);
    cv::resize(greyCrop, g, padded, 0, 0, cv::INTER_AREA);
    cv::resize(inkCrop,  k, padded, 0, 0, cv::INTER_NEAREST);

    g.convertTo(g, CV_32F);
    cv::Scalar m, sd;
    cv::meanStdDev(g, m, sd);
    /*
     * Standardise inside the patch. Exposure, part brightness and magnification
     * all differ legitimately between two good parts; shape does not. A patch
     * with no variation at all cannot be standardised and is refused rather than
     * turned into a divide-by-zero.
     */
    if (sd[0] < 1e-6) return s;
    g = (g - m[0]) / sd[0];

    cv::threshold(k, k, 127, 255, cv::THRESH_BINARY);
    s.grey = g;
    s.ink  = k;
    s.ok   = true;
    return s;
}

void Bank::add(const std::string &label, const Sample &s)
{
    if (label.empty() || !s.ok) return;
    m_pending[label].push_back(s);
    m_finalised = false;
}

void Bank::finalise()
{
    for (const auto &kv : m_pending) {
        const std::vector<Sample> &v = kv.second;
        if (v.empty()) continue;

        Exemplar e;
        e.label   = kv.first;
        e.samples = int(v.size());
        e.grey    = cv::Mat::zeros(kPatchH, kPatchW, CV_32F);
        cv::Mat votes = cv::Mat::zeros(kPatchH, kPatchW, CV_32F);
        /*
         * Align each sample to the first before averaging, or two samples that
         * differ only by a pixel of box placement would average into a blurred
         * glyph that then matches nothing well.
         */
        const cv::Mat ref0 = centreOf(v.front().grey);
        for (const Sample &s : v) {
            int dx = 0, dy = 0;
            if (&s != &v.front()) bestAlignment(s.grey, ref0, &dx, &dy);
            cv::Mat gc = centreOf(s.grey, dx, dy);
            cv::Mat kc = centreOf(s.ink,  dx, dy);
            if (gc.empty() || kc.empty()) { gc = centreOf(s.grey); kc = centreOf(s.ink); }
            if (gc.empty() || kc.empty()) continue;
            e.grey += gc;
            cv::Mat f;
            kc.convertTo(f, CV_32F, 1.0 / 255.0);
            votes += f;
        }
        e.grey /= double(v.size());
        /*
         * Majority vote on the ink, not a mean: a pixel either is marking or is
         * not, and averaging would blur every class's edges into a grey halo
         * that overlaps everything.
         */
        cv::threshold(votes, votes, double(v.size()) * 0.5, 255, cv::THRESH_BINARY);
        votes.convertTo(e.ink, CV_8U);

        // how consistent the taught samples were with their own mean
        if (v.size() > 1) {
            cv::Scalar m, sd;
            cv::meanStdDev(e.grey, m, sd);
            cv::Mat ref = sd[0] > 1e-6 ? cv::Mat((e.grey - m[0]) / sd[0]) : e.grey;
            double sum = 0;
            for (const Sample &s : v) sum += bestAlignment(s.grey, ref, nullptr, nullptr);
            e.spread = sum / double(v.size());
        }
        m_exemplars[kv.first] = e;
    }
    m_pending.clear();
    m_finalised = true;
}

bool Bank::has(const std::string &label) const
{
    const auto it = m_exemplars.find(label);
    return it != m_exemplars.end() && it->second.valid();
}

const Exemplar *Bank::get(const std::string &label) const
{
    const auto it = m_exemplars.find(label);
    return it == m_exemplars.end() ? nullptr : &it->second;
}

int Bank::sampleCount() const
{
    int n = 0;
    for (const auto &kv : m_exemplars) n += kv.second.samples;
    return n;
}

std::vector<std::string> Bank::labels() const
{
    std::vector<std::string> out;
    for (const auto &kv : m_exemplars) out.push_back(kv.first);
    return out;
}

Score Bank::compare(const std::string &label, const Sample &s) const
{
    Score sc;
    if (!s.ok)           { sc.why = "nothing to compare"; return sc; }
    const Exemplar *e = get(label);
    /*
     * Never compare against a class that was not taught. Falling back to the
     * nearest taught class, or to some average, would invent a judgement from
     * data that does not exist -- and it would read as a confident one.
     */
    if (!e)              { sc.why = "no exemplar taught for \"" + label + "\""; return sc; }

    cv::Scalar m, sd;
    cv::meanStdDev(e->grey, m, sd);
    const cv::Mat ref = sd[0] > 1e-6 ? cv::Mat((e->grey - m[0]) / sd[0]) : e->grey;

    int dx = 0, dy = 0;
    sc.compared     = true;
    sc.correlation  = bestAlignment(s.grey, ref, &dx, &dy);
    sc.shiftX = dx; sc.shiftY = dy;
    {   // the ink overlap is measured at the SAME alignment, not a second one
        cv::Mat kc = centreOf(s.ink, dx, dy);
        if (kc.empty()) kc = centreOf(s.ink);
        sc.overlap = iou(e->ink, kc);
    }
    sc.taughtFrom   = e->samples;
    sc.taughtSpread = e->spread;
    return sc;
}

cv::Mat Bank::render() const
{
    if (m_exemplars.empty()) return cv::Mat();
    const int scale = 3, pad = 8, cellW = kPatchW * scale + pad;
    const int cellH = kPatchH * scale + pad + 18;
    const int cols  = std::min<int>(12, int(m_exemplars.size()));
    const int rows  = int((m_exemplars.size() + size_t(cols) - 1) / size_t(cols));
    cv::Mat sheet(rows * cellH + pad + 24, cols * cellW + pad, CV_8UC3,
                  cv::Scalar(250, 250, 250));
    cv::putText(sheet, "taught exemplars (confirmed-good parts only)",
                cv::Point(pad, 18), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(30, 30, 30), 1, cv::LINE_AA);

    int i = 0;
    for (const auto &kv : m_exemplars) {
        const int cx = pad + (i % cols) * cellW;
        const int cy = 24 + (i / cols) * cellH;
        ++i;
        cv::Mat vis;
        cv::normalize(kv.second.grey, vis, 0, 255, cv::NORM_MINMAX);
        vis.convertTo(vis, CV_8U);
        cv::resize(vis, vis, cv::Size(kPatchW * scale, kPatchH * scale), 0, 0,
                   cv::INTER_NEAREST);
        cv::cvtColor(vis, vis, cv::COLOR_GRAY2BGR);
        const cv::Rect dst(cx, cy, vis.cols, vis.rows);
        if (dst.br().x < sheet.cols && dst.br().y < sheet.rows) vis.copyTo(sheet(dst));
        cv::putText(sheet, kv.second.label + " x" + std::to_string(kv.second.samples),
                    cv::Point(cx, cy + vis.rows + 13), cv::FONT_HERSHEY_SIMPLEX, 0.38,
                    cv::Scalar(40, 40, 40), 1, cv::LINE_AA);
    }
    return sheet;
}

bool Bank::save(const std::string &path) const
{
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) return false;
    fs << "patchW" << kPatchW << "patchH" << kPatchH;
    fs << "classes" << "[";
    for (const auto &kv : m_exemplars) {
        fs << "{" << "label" << kv.second.label
                  << "samples" << kv.second.samples
                  << "spread" << kv.second.spread
                  << "grey" << kv.second.grey
                  << "ink" << kv.second.ink << "}";
    }
    fs << "]";
    return true;
}

bool Bank::load(const std::string &path)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    int w = 0, h = 0;
    fs["patchW"] >> w; fs["patchH"] >> h;
    if (w != kPatchW || h != kPatchH) return false;   // a bank of another shape
    m_exemplars.clear();
    const cv::FileNode cls = fs["classes"];
    for (const auto &n : cls) {
        Exemplar e;
        n["label"] >> e.label;
        n["samples"] >> e.samples;
        n["spread"] >> e.spread;
        n["grey"] >> e.grey;
        n["ink"] >> e.ink;
        if (!e.label.empty() && e.valid()) m_exemplars[e.label] = e;
    }
    m_finalised = true;
    return !m_exemplars.empty();
}

} // namespace exemplar

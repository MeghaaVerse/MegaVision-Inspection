#include "GlyphSearch.h"

#include <algorithm>
#include <map>

#include <opencv2/imgproc.hpp>

namespace glyphsearch {

namespace {

/* Background removed, so what is matched is structure rather than exposure. */
cv::Mat flatten(const cv::Mat &src, double sigma)
{
    if (src.empty()) return cv::Mat();
    cv::Mat g = src;
    if (g.channels() == 3) cv::cvtColor(g, g, cv::COLOR_BGR2GRAY);
    else if (g.channels() == 4) cv::cvtColor(g, g, cv::COLOR_BGRA2GRAY);
    cv::Mat bg, out;
    cv::GaussianBlur(g, bg, cv::Size(0, 0), std::max(1.0, sigma));
    cv::subtract(g, bg, out, cv::noArray(), CV_32F);
    return out;
}

/* Do two hits name the same place? */
bool samePlace(const Hit &a, const Hit &b, double fraction)
{
    const int slack = int(fraction * std::min(a.box.width, b.box.width));
    return std::abs(a.box.x - b.box.x) <= slack
        && std::abs(a.box.y - b.box.y) <= slack;
}

} // namespace

std::vector<Hit> find(const cv::Mat &regionGrey, const fontlib::Library &library,
                      const Params &p)
{
    std::vector<Hit> hits;
    const cv::Mat hay = flatten(regionGrey, p.flattenSigma);
    if (hay.empty()) return hits;

    /*
     * Every taught crop is a template. Crops of one character are kept
     * separate rather than averaged: two presentations of an 'A' differ, and
     * whichever is closer to what is on the part should be the one that
     * answers for it.
     */
    for (const fontlib::Glyph &g : library.glyphs()) {
        if (g.grey.empty()) continue;
        const cv::Mat tpl = flatten(g.grey, p.flattenSigma);
        if (tpl.empty()) continue;
        /* A template larger than the region cannot be searched for. That is a
         * region drawn smaller than the character, not a missing character. */
        if (tpl.cols > hay.cols || tpl.rows > hay.rows) continue;

        cv::Mat response;
        cv::matchTemplate(hay, tpl, response, cv::TM_CCOEFF_NORMED);

        /*
         * Every peak above the floor, not only the best one: a region may hold
         * several characters, and taking one maximum per template would find
         * the first 'A' of "AA" and miss the second.
         */
        cv::Mat strong = response >= p.minScore;
        while (true) {
            double mn, mx; cv::Point mnl, mxl;
            cv::minMaxLoc(response, &mn, &mx, &mnl, &mxl, strong);
            if (mx < p.minScore) break;
            Hit h;
            h.label = g.label;
            h.score = mx;
            h.box = cv::Rect(mxl.x, mxl.y, tpl.cols, tpl.rows);
            hits.push_back(h);
            /* Blank this peak's neighbourhood so the next search finds a
             * different place rather than the same one one pixel over. */
            const cv::Rect around(
                std::max(0, mxl.x - tpl.cols / 2), std::max(0, mxl.y - tpl.rows / 2),
                tpl.cols, tpl.rows);
            strong(around & cv::Rect(0, 0, strong.cols, strong.rows)).setTo(0);
            if (int(hits.size()) > p.maxCandidates * 4) break;
        }
    }

    if (hits.empty()) return hits;

    /*
     * One character per place.
     *
     * Several templates match the same spot -- that is what a font library
     * does -- so the strongest wins it and the next strongest becomes its
     * runner-up, which is what an operator needs to see when a call was close.
     */
    std::sort(hits.begin(), hits.end(),
              [](const Hit &a, const Hit &b) { return a.score > b.score; });
    std::vector<Hit> kept;
    for (const Hit &h : hits) {
        bool taken = false;
        for (Hit &k : kept)
            if (samePlace(h, k, p.overlapFraction)) {
                taken = true;
                if (k.runnerUp.empty() && h.label != k.label) {
                    k.runnerUp = h.label;
                    k.runnerUpScore = h.score;
                }
                break;
            }
        if (!taken) kept.push_back(h);
        if (int(kept.size()) >= p.maxCandidates) break;
    }

    /* Reading order. */
    std::sort(kept.begin(), kept.end(),
              [](const Hit &a, const Hit &b) { return a.box.x < b.box.x; });
    return kept;
}

std::string textOf(const std::vector<Hit> &hits)
{
    std::string out;
    for (const Hit &h : hits) out += h.label;
    return out;
}

} // namespace glyphsearch

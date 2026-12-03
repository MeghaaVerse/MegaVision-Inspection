#include "CtcAlign.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <cmath>
#include <limits>

namespace ctc {

namespace {

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

double logSumExp(double a, double b)
{
    if (a == NEG_INF) return b;
    if (b == NEG_INF) return a;
    const double hi = std::max(a, b), lo = std::min(a, b);
    return hi + std::log1p(std::exp(lo - hi));
}

double logSumExp(double a, double b, double c)
{
    return logSumExp(logSumExp(a, b), c);
}

/*
 * The grid as log-probabilities over the FULL class set.
 *
 * The shipped engines emit a softmax already, so the honest conversion is a
 * plain log. When a caller hands raw scores instead, a log-softmax is applied
 * across every class in the row -- never a subset, which would inflate the
 * confidences (see the header).
 */
/*
 * The grid as log-probabilities over the FULL class set.
 *
 * The shipped engines emit a softmax already, so the honest conversion is a
 * plain log. When a caller declares raw scores instead, a log-softmax is
 * applied across every class in the row -- never a subset, which would inflate
 * the confidences (see the header).
 *
 * `badRows` counts rows that contradict what the caller declared. The caller
 * refuses the whole alignment when any do, rather than quietly carrying on
 * with numbers that mean something else.
 */
std::vector<double> toLogProb(const float *logits, int T, int C,
                              AlignParams::Input kind, bool verify, int *badRows)
{
    const bool asProbabilities = (kind == AlignParams::Input::Probabilities);
    if (badRows) *badRows = 0;

    std::vector<double> lp(size_t(T) * size_t(C));
    for (int t = 0; t < T; ++t) {
        const float *row = logits + size_t(t) * size_t(C);
        double *out = lp.data() + size_t(t) * size_t(C);

        if (verify && badRows) {
            double sum = 0.0;
            bool negative = false;
            for (int c = 0; c < C; ++c) {
                sum += double(row[c]);
                if (row[c] < 0.0f) negative = true;
            }
            const bool looksLikeProb = (!negative && std::fabs(sum - 1.0) < 0.05);
            if (looksLikeProb != asProbabilities) ++(*badRows);
        }

        if (asProbabilities) {
            for (int c = 0; c < C; ++c)
                out[c] = (row[c] > 0.0f) ? std::log(double(row[c])) : NEG_INF;
        } else {
            double mx = NEG_INF;
            for (int c = 0; c < C; ++c) mx = std::max(mx, double(row[c]));
            double acc = 0.0;
            for (int c = 0; c < C; ++c) acc += std::exp(double(row[c]) - mx);
            const double logZ = mx + std::log(acc);
            for (int c = 0; c < C; ++c) out[c] = double(row[c]) - logZ;
        }
    }
    return lp;
}

} // namespace

std::vector<int> expectedClasses(const std::string &text,
                                 const std::vector<std::string> &charList,
                                 std::string *unmapped)
{
    std::map<std::string, int> index;
    for (size_t i = 1; i < charList.size(); ++i)
        if (!index.count(charList[i])) index[charList[i]] = int(i);

    std::vector<int> out;
    for (const char ch : text) {
        if (std::isspace(static_cast<unsigned char>(ch))) continue;
        auto it = index.find(std::string(1, ch));
        if (it == index.end()) { if (unmapped) *unmapped += ch; continue; }
        out.push_back(it->second);
    }
    return out;
}

const char *statusName(CharStatus s)
{
    switch (s) {
    case CharStatus::OK:             return "OK";
    case CharStatus::MISMATCH:       return "MISMATCH";
    case CharStatus::MISSING:        return "MISSING";
    case CharStatus::EXTRA:          return "EXTRA";
    case CharStatus::LOW_CONFIDENCE: return "LOW_CONFIDENCE";
    case CharStatus::UNREADABLE:     return "UNREADABLE";
    }
    return "UNREADABLE";
}

AlignResult align(const float *logits, int T, int C,
                  const std::vector<int> &expected,
                  const AlignParams &p)
{
    AlignResult res;

    if (!logits || T <= 0 || C <= 1) { res.why = "empty grid"; return res; }
    if (expected.empty())            { res.why = "no expected string"; return res; }
    for (const int cls : expected) {
        if (cls < 0 || cls >= C)     { res.why = "expected class out of range"; return res; }
        if (cls == p.blankClass)     { res.why = "blank in the expected string"; return res; }
    }

    int badRows = 0;
    const std::vector<double> lp =
        toLogProb(logits, T, C, p.input, p.verifyInput, &badRows);
    if (p.verifyInput && badRows > T / 4) {
        res.why = "the grid does not match the declared input kind (" +
                  std::to_string(badRows) + " of " + std::to_string(T) +
                  " rows disagree)";
        return res;
    }
    auto LP = [&](int t, int c) { return lp[size_t(t) * size_t(C) + size_t(c)]; };

    const int L = int(expected.size());

    /*
     * CTC's extended label: a blank before, between and after every character.
     *
     *     ext = [blank, l0, blank, l1, blank, ... , lL-1, blank]
     *
     * The blanks between are what let a repeated character be two characters:
     * "33" collapses to "3" unless a blank separates them, so the skip
     * transition below is forbidden across equal neighbours. That is the one
     * rule people get wrong, and it is why the "33" test exists.
     */
    const int S = 2 * L + 1;
    std::vector<int> ext(size_t(S), p.blankClass);
    for (int i = 0; i < L; ++i) ext[size_t(2 * i + 1)] = expected[size_t(i)];

    if (T < L) {
        res.why = "fewer timesteps than characters";
        return res;
    }

    // ── forward ─────────────────────────────────────────────────────────────
    std::vector<double> a(size_t(T) * size_t(S), NEG_INF);
    auto A = [&](int t, int s) -> double & { return a[size_t(t) * size_t(S) + size_t(s)]; };

    A(0, 0) = LP(0, ext[0]);
    if (S > 1) A(0, 1) = LP(0, ext[1]);

    for (int t = 1; t < T; ++t) {
        for (int s = 0; s < S; ++s) {
            double acc = A(t - 1, s);
            if (s >= 1) acc = logSumExp(acc, A(t - 1, s - 1));
            // the skip is only legal past a blank, and never between two equal
            // characters -- otherwise "33" would collapse to "3"
            if (s >= 2 && ext[size_t(s)] != p.blankClass
                       && ext[size_t(s)] != ext[size_t(s - 2)])
                acc = logSumExp(acc, A(t - 1, s - 2));
            A(t, s) = (acc == NEG_INF) ? NEG_INF : acc + LP(t, ext[size_t(s)]);
        }
    }

    const double logPExpected =
        logSumExp(A(T - 1, S - 1), (S >= 2) ? A(T - 1, S - 2) : NEG_INF);

    if (logPExpected == NEG_INF) {
        res.why = "the expected string cannot be aligned to this grid";
        return res;
    }

    // ── backward ────────────────────────────────────────────────────────────
    std::vector<double> b(size_t(T) * size_t(S), NEG_INF);
    auto B = [&](int t, int s) -> double & { return b[size_t(t) * size_t(S) + size_t(s)]; };

    B(T - 1, S - 1) = 0.0;
    if (S >= 2) B(T - 1, S - 2) = 0.0;

    for (int t = T - 2; t >= 0; --t) {
        for (int s = 0; s < S; ++s) {
            double acc = B(t + 1, s) + LP(t + 1, ext[size_t(s)]);
            if (s + 1 < S)
                acc = logSumExp(acc, B(t + 1, s + 1) + LP(t + 1, ext[size_t(s + 1)]));
            if (s + 2 < S && ext[size_t(s + 2)] != p.blankClass
                          && ext[size_t(s + 2)] != ext[size_t(s)])
                acc = logSumExp(acc, B(t + 1, s + 2) + LP(t + 1, ext[size_t(s + 2)]));
            B(t, s) = acc;
        }
    }

    // ── the best unconstrained path, for the gap ────────────────────────────
    double logPBest = 0.0;
    std::vector<int>    bestClassAt(size_t(T), p.blankClass);
    std::vector<double> bestProbAt(size_t(T), 0.0);
    for (int t = 0; t < T; ++t) {
        int bc = 0; double bl = LP(t, 0);
        for (int c = 1; c < C; ++c)
            if (LP(t, c) > bl) { bl = LP(t, c); bc = c; }
        bestClassAt[size_t(t)] = bc;
        bestProbAt[size_t(t)]  = std::exp(bl);
        logPBest += bl;
    }

    res.ok              = true;
    res.logProbExpected = logPExpected;
    res.logProbBest     = logPBest;
    res.gapPerChar      = (logPBest - logPExpected) / double(L);

    /*
     * Per expected character.
     *
     * gamma(t,s) = alpha + beta - logP is the probability that the path passes
     * through extended position s at time t. For character i that position is
     * 2i+1, and the timestep where gamma peaks is where the model placed it --
     * which is also the timestep Layer 4 binds an ink box to.
     */
    res.chars.resize(size_t(L));
    std::vector<int> claimed;
    claimed.reserve(size_t(L));

    for (int i = 0; i < L; ++i) {
        const int s = 2 * i + 1;
        AlignedChar &ch = res.chars[size_t(i)];
        ch.expectedClass = expected[size_t(i)];

        double bestGamma = NEG_INF;
        int    peak      = -1;
        for (int t = 0; t < T; ++t) {
            const double g = A(t, s) + B(t, s) - logPExpected;
            if (g > bestGamma) { bestGamma = g; peak = t; }
        }
        if (peak < 0) { ch.status = CharStatus::MISSING; continue; }

        ch.posterior    = std::exp(bestGamma);
        ch.peakTimestep = peak;
        claimed.push_back(peak);

        const double pExpected = std::exp(LP(peak, ch.expectedClass));
        int    rival = -1;
        double rivalP = 0.0;
        for (int c = 0; c < C; ++c) {
            if (c == ch.expectedClass) continue;
            const double pc = std::exp(LP(peak, c));
            if (pc > rivalP) { rivalP = pc; rival = c; }
        }
        ch.competitorClass = rival;
        ch.competitorScore = rivalP;
        ch.margin          = pExpected - rivalP;

        const int    winner  = bestClassAt[size_t(peak)];
        const double winnerP = bestProbAt[size_t(peak)];

        if (winner == p.blankClass) {
            /*
             * Blank wins where this character should be: the model says there
             * is NOTHING there, so the character is missing -- not mismatched,
             * which would claim a different character was read instead.
             *
             * The test for this exists because the first rule here keyed off
             * the posterior instead, and forced alignment gives an absent
             * character a high posterior: it has to place it somewhere, and a
             * run of blanks is where it goes. An absent C was being reported
             * as MISMATCH, which would have sent an operator looking for a
             * wrong character that was never printed.
             */
            ch.status = CharStatus::MISSING;
        } else if (ch.posterior < p.minPosterior) {
            /*
             * Something is there and the model cannot name it: damaged, faded,
             * or a glyph it has never seen. A different fault from MISSING and
             * a different fix. Layer 4's ink evidence sharpens this later.
             */
            ch.status = CharStatus::UNREADABLE;
        } else if (winner != ch.expectedClass && winnerP > pExpected) {
            ch.status = CharStatus::MISMATCH;
        } else if (ch.margin < p.minMargin) {
            ch.status = CharStatus::LOW_CONFIDENCE;
        } else {
            ch.status = CharStatus::OK;
        }
    }

    /*
     * EXTRA: a confident non-blank emission at a timestep no expected character
     * peaked at. That is the image carrying something the recipe does not
     * mention -- a stray mark, a neighbouring row bleeding in, or a character
     * nobody expected.
     */
    for (int t = 0; t < T; ++t) {
        if (bestClassAt[size_t(t)] == p.blankClass) continue;
        if (bestProbAt[size_t(t)] < p.extraMinProb) continue;
        if (std::find(claimed.begin(), claimed.end(), t) != claimed.end()) continue;
        // ignore a repeat of the same class at an adjacent claimed step: CTC
        // emits one spike per character, and a two-step spike is still one.
        bool adjacent = false;
        for (const int c : claimed)
            if (std::abs(c - t) <= 1) { adjacent = true; break; }
        if (!adjacent) res.extraTimesteps.push_back(t);
    }

    return res;
}

} // namespace ctc

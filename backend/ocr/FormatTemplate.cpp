#include "FormatTemplate.h"

#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <regex>
#include <sstream>

namespace format {

const char *slotName(Slot s)
{
    switch (s) {
    case Slot::Any:     return "any";
    case Slot::Letter:  return "letter";
    case Slot::Upper:   return "upper-case letter";
    case Slot::Lower:   return "lower-case letter";
    case Slot::Digit:   return "digit";
    case Slot::Alnum:   return "letter or digit";
    case Slot::Space:   return "space";
    case Slot::Literal: return "literal";
    case Slot::Custom:  return "one of a set";
    }
    return "?";
}

const char *fieldKindName(FieldKind k)
{
    switch (k) {
    case FieldKind::None:        return "none";
    case FieldKind::DayOfMonth:  return "day of month";
    case FieldKind::MonthNumber: return "month number";
    case FieldKind::MonthAbbrev: return "month abbreviation";
    case FieldKind::Year2:       return "two-digit year";
    case FieldKind::Year4:       return "four-digit year";
    case FieldKind::JulianDay:   return "Julian day";
    case FieldKind::Shift:       return "shift";
    case FieldKind::Serial:      return "serial";
    case FieldKind::Regex:       return "pattern";
    }
    return "?";
}

bool parseMask(const std::string &mask, Template &out, std::string *why)
{
    out.positions.clear();
    for (size_t i = 0; i < mask.size(); ++i) {
        Position p;
        const char c = mask[i];
        if (c == '\\') {
            if (i + 1 >= mask.size()) {
                if (why) *why = "the mask ends with a backslash, which escapes nothing";
                return false;
            }
            p.slot = Slot::Literal;
            p.literal = mask[++i];
        } else if (c == '[') {
            const size_t close = mask.find(']', i);
            if (close == std::string::npos) {
                if (why) *why = "a '[' in the mask has no matching ']'";
                return false;
            }
            p.slot = Slot::Custom;
            p.allowed = mask.substr(i + 1, close - i - 1);
            if (p.allowed.empty()) {
                if (why) *why = "an empty [] allows nothing, so no reading could pass";
                return false;
            }
            i = close;
        } else {
            switch (c) {
            case '?': p.slot = Slot::Any;   break;
            case 'A': p.slot = Slot::Letter; break;
            case 'U': p.slot = Slot::Upper; break;
            case 'L': p.slot = Slot::Lower; break;
            case '9': p.slot = Slot::Digit; break;
            case 'N': p.slot = Slot::Alnum; break;
            case '_': p.slot = Slot::Space; break;
            default:  p.slot = Slot::Literal; p.literal = c; break;
            }
        }
        out.positions.push_back(p);
    }
    if (out.positions.empty() && why)
        *why = "the mask is empty, so it describes no shape";
    return !out.positions.empty();
}

namespace {

/* "a digit" but "an upper case letter": the operator reads these. */
const char *article(const char *noun)
{
    const char c = noun[0];
    return (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') ? "an" : "a";
}

/* Small message builders. No OpenCV here on purpose: this module is pure and
 * links into a test with nothing but the standard library. */
std::string fmt(const char *f, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

bool slotAccepts(const Position &p, char c)
{
    const unsigned char u = static_cast<unsigned char>(c);
    switch (p.slot) {
    case Slot::Any:     return true;
    case Slot::Letter:  return std::isalpha(u) != 0;
    case Slot::Upper:   return std::isupper(u) != 0;
    case Slot::Lower:   return std::islower(u) != 0;
    case Slot::Digit:   return std::isdigit(u) != 0;
    case Slot::Alnum:   return std::isalnum(u) != 0;
    case Slot::Space:   return c == ' ';
    case Slot::Literal: return c == p.literal;
    case Slot::Custom:  return p.allowed.find(c) != std::string::npos;
    }
    return false;
}

const char *kMonths[12] = { "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                            "JUL", "AUG", "SEP", "OCT", "NOV", "DEC" };

bool allDigits(const std::string &s)
{
    if (s.empty()) return false;
    for (char c : s) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    return true;
}

/*
 * One field, checked as a value.
 *
 * A date field cannot be checked against a known value -- that is the point of
 * a variable field -- but it can be checked for being a possible one, and
 * "this is not a month" is a real finding on a real part.
 */
bool fieldAccepts(const Field &f, const std::string &run, std::string *what)
{
    auto bad = [&](const std::string &msg) { if (what) *what = msg; return false; };
    switch (f.kind) {
    case FieldKind::None:
        return true;
    case FieldKind::DayOfMonth: {
        if (!allDigits(run)) return bad("'" + run + "' is not a number of a day");
        const long v = std::atol(run.c_str());
        if (v < 1 || v > 31) return bad("'" + run + "' is not a day of any month");
        return true;
    }
    case FieldKind::MonthNumber: {
        if (!allDigits(run)) return bad("'" + run + "' is not a month number");
        const long v = std::atol(run.c_str());
        if (v < 1 || v > 12) return bad("'" + run + "' is not a month number");
        return true;
    }
    case FieldKind::MonthAbbrev: {
        std::string up = run;
        for (char &c : up) c = char(std::toupper(static_cast<unsigned char>(c)));
        for (const char *m : kMonths) if (up == m) return true;
        return bad("'" + run + "' is not a month");
    }
    case FieldKind::Year2:
        if (!allDigits(run) || run.size() != 2) return bad("'" + run + "' is not a two-digit year");
        return true;
    case FieldKind::Year4: {
        if (!allDigits(run) || run.size() != 4) return bad("'" + run + "' is not a four-digit year");
        return true;
    }
    case FieldKind::JulianDay: {
        if (!allDigits(run)) return bad("'" + run + "' is not a Julian day");
        const long v = std::atol(run.c_str());
        if (v < 1 || v > 366) return bad("'" + run + "' is not a day of any year");
        return true;
    }
    case FieldKind::Shift: {
        if (f.allowed.empty()) return true;
        if (run.size() != 1 || f.allowed.find(run[0]) == std::string::npos)
            return bad("'" + run + "' is not one of the shifts '" + f.allowed + "'");
        return true;
    }
    case FieldKind::Serial: {
        if (!allDigits(run)) return bad("'" + run + "' is not a serial number");
        if (f.minValue != 0 || f.maxValue != 0) {
            const long v = std::atol(run.c_str());
            if (v < f.minValue || v > f.maxValue)
                return bad(fmt("'%s' is outside the range %ld..%ld this recipe allows",
                               run.c_str(), f.minValue, f.maxValue));
        }
        return true;
    }
    case FieldKind::Regex: {
        if (f.pattern.empty()) return true;
        try {
            if (!std::regex_match(run, std::regex(f.pattern, std::regex::extended)))
                return bad("'" + run + "' does not match the pattern " + f.pattern);
        } catch (const std::regex_error &) {
            /* A broken pattern is a RECIPE fault, reported as a violation so
             * somebody fixes it -- never passed over, which would turn a
             * mistyped expression into a check that always succeeds. */
            return bad("the pattern '" + f.pattern + "' is not a valid expression, so "
                       "this field cannot be checked");
        }
        return true;
    }
    }
    return true;
}

} // namespace

Check check(const std::string &text, const Template &t)
{
    Check out;
    if (t.empty()) { out.ok = true; return out; }

    if (!t.positions.empty() && text.size() != t.positions.size()) {
        Violation v;
        v.isLength = true;
        v.what = fmt("the reading is %zu character(s) long; the format describes %zu",
                     text.size(), t.positions.size());
        out.violations.push_back(v);
        /* Length is reported and the positions are still checked as far as they
         * go: "one character short AND the wrong letter at 2" is more useful to
         * an operator than stopping at the first problem. */
    }

    const size_t n = std::min(text.size(), t.positions.size());
    for (size_t i = 0; i < n; ++i) {
        if (slotAccepts(t.positions[i], text[i])) continue;
        Violation v;
        v.position = int(i);
        const Position &p = t.positions[i];
        if (p.slot == Slot::Literal)
            v.what = fmt("position %d holds '%c' where the format requires '%c'",
                         int(i) + 1, text[i], p.literal);
        else if (p.slot == Slot::Custom)
            v.what = fmt("position %d holds '%c', which is not one of '%s'",
                         int(i) + 1, text[i], p.allowed.c_str());
        else
            v.what = fmt("position %d holds '%c' where the format requires %s %s",
                         int(i) + 1, text[i], article(slotName(p.slot)),
                         slotName(p.slot));
        out.violations.push_back(v);
    }

    for (const Field &f : t.fields) {
        if (f.start < 0 || f.length <= 0) continue;
        if (size_t(f.start + f.length) > text.size()) {
            Violation v;
            v.position = f.start;
            v.length = f.length;
            v.fieldName = f.name.empty() ? fieldKindName(f.kind) : f.name;
            v.what = "the reading is too short to hold the " + v.fieldName;
            out.violations.push_back(v);
            continue;
        }
        const std::string run = text.substr(size_t(f.start), size_t(f.length));
        std::string what;
        if (!fieldAccepts(f, run, &what)) {
            Violation v;
            v.position = f.start;
            v.length = f.length;
            v.fieldName = f.name.empty() ? fieldKindName(f.kind) : f.name;
            v.what = v.fieldName + ": " + what;
            out.violations.push_back(v);
        }
    }

    out.ok = out.violations.empty();
    return out;
}

std::string Check::summary() const
{
    if (ok) return "the reading has the shape the recipe describes";
    std::ostringstream os;
    os << violations.size() << " format violation(s): ";
    for (size_t i = 0; i < violations.size(); ++i) {
        if (i) os << "; ";
        os << violations[i].what;
    }
    return os.str();
}

std::vector<int> spacesFromPitch(const std::vector<double> &centres, double gapOverPitch)
{
    std::vector<int> out;
    if (centres.size() < 3) return out;
    std::vector<double> gaps;
    for (size_t i = 1; i < centres.size(); ++i) gaps.push_back(centres[i] - centres[i - 1]);
    std::vector<double> sorted = gaps;
    std::sort(sorted.begin(), sorted.end());
    const double pitch = sorted[sorted.size() / 2];
    if (pitch <= 0) return out;
    for (size_t i = 0; i < gaps.size(); ++i)
        if (gaps[i] > pitch * gapOverPitch) out.push_back(int(i) + 1);
    return out;
}

} // namespace format

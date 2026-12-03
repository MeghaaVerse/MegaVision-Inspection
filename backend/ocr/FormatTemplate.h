#ifndef VIZBOT_OCR_FORMAT_TEMPLATE_H
#define VIZBOT_OCR_FORMAT_TEMPLATE_H

/*  FormatTemplate — the shape a marking is allowed to have.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Most industrial markings are not one fixed string. They are a shape: two
 *  letters, four digits, a dash, a date code, a shift letter. The expected
 *  string is only known for the fixed part; the rest varies by the hour and
 *  still has to be verified.
 *
 *  So a template describes the shape, position by position, and this REPORTS
 *  what does not fit it.
 *
 *  IT NEVER SUBSTITUTES.
 *
 *  The released character filter corrects a reading toward its template -- a
 *  '0' where a letter is required becomes 'O'. For reading that is helpful.
 *  For VERIFICATION it is the single most dangerous thing the code could do:
 *  the template would then supply the very character the part is being checked
 *  for, and a part stamped '0' where it should carry 'O' would pass because
 *  the software corrected it. Here a violation is an output, never an edit.
 *
 *  WHAT A FIELD IS FOR
 *
 *  A date, a shift or a serial cannot be checked against a fixed string, but it
 *  can be checked for being a possible one: 'JUN' is a month and 'JUX' is not;
 *  '32' is not a day. That is a real check and it is the only one available
 *  where the expected value is not known until the part is made.
 */

#include <string>
#include <vector>

namespace format {

/* What one position may hold. */
enum class Slot {
    Any,        // anything
    Letter,     // A-Z, a-z
    Upper,
    Lower,
    Digit,
    Alnum,
    Space,
    Literal,    // exactly the character in `literal`
    Custom      // one of `allowed`
};

const char *slotName(Slot s);

/* A run of positions checked together as a value, not character by character. */
enum class FieldKind {
    None,
    DayOfMonth,     // 1..31
    MonthNumber,    // 1..12
    MonthAbbrev,    // JAN..DEC
    Year2, Year4,
    JulianDay,      // 1..366
    Shift,          // one of `allowed`, e.g. "ABC"
    Serial,         // digits, optionally bounded
    Regex           // a POSIX extended regular expression over the run
};

const char *fieldKindName(FieldKind k);

struct Field
{
    FieldKind kind = FieldKind::None;
    int start = 0, length = 0;     // position range in the string
    std::string allowed;           // Shift: the permitted letters
    std::string pattern;           // Regex: the expression
    long minValue = 0, maxValue = 0;  // Serial: 0,0 means unbounded
    std::string name;              // what to call it in a report
};

struct Position
{
    Slot slot = Slot::Any;
    char literal = 0;
    std::string allowed;           // Custom
};

/*
 * A template. Built from a mask string, or filled in by hand.
 *
 * Mask syntax, one character per position:
 *     ?  anything        A  letter       U  upper        L  lower
 *     9  digit           N  alnum        _  space
 *     [ABC]  one of      \x  the literal x
 * Anything else is a literal, so "AA-9999" means two letters, a dash, four
 * digits, which is what an engineer would write down.
 */
struct Template
{
    std::vector<Position> positions;
    std::vector<Field>    fields;

    /* Free text: no shape to check. An empty template never objects. */
    bool empty() const { return positions.empty() && fields.empty(); }
    int  length() const { return int(positions.size()); }
};

/* Parses the mask. `why` carries the reason when it cannot. */
bool parseMask(const std::string &mask, Template &out, std::string *why = nullptr);

/* One thing wrong with a reading. */
struct Violation
{
    int position = -1;             // -1 for a whole-string or field problem
    int length = 1;
    std::string what;              // "position 3 holds '0' where a letter is required"
    std::string fieldName;
    bool isLength = false;
};

struct Check
{
    bool ok = false;
    std::vector<Violation> violations;

    /* One line for a log. */
    std::string summary() const;
};

/*
 * Does `text` have the shape this template describes?
 *
 * Case is NOT folded. A template that says upper case means upper case, and
 * folding here would hide exactly the difference an operator asked to check.
 */
Check check(const std::string &text, const Template &t);

/*
 * Word gaps, checked by pitch rather than by the template.
 *
 * `centres` are the character centres in pixels, left to right. A gap wider
 * than `gapOverPitch` pitches is a space. Returns where the spaces are, so a
 * caller can compare them with the template's Space positions -- a marking
 * read as "AB1234" when the part carries "AB 1234" is a different marking, and
 * the recogniser frequently drops the space.
 */
std::vector<int> spacesFromPitch(const std::vector<double> &centres,
                                 double gapOverPitch = 1.6);

} // namespace format

#endif // VIZBOT_OCR_FORMAT_TEMPLATE_H

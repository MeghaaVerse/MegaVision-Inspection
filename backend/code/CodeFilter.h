#ifndef CODE_FILTER_H
#define CODE_FILTER_H

/*  code_filter.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  CodeFilterProcessor — applies a CodeFilterRule (models/code_filter_model.h)
 *  to one decoded code string as a whole.
 *
 *  Deliberately the WHOLE-STRING counterpart to filter/char_filter.h's
 *  CharFilterProcessor, which operates per-character-position — see the
 *  banner comment in code_filter_model.h for why they're separate. There is
 *  no correction/substitution step here (a barcode payload isn't "fixable"
 *  the way a misread OCR character is) — a code either passes every enabled
 *  rule or it's dropped from the result set before judging.
 *
 *  When every *Enabled flag in the rule is false, passes() is a pass-through
 *  (matches CharFilterProcessor's "disabled == pass-through" convention).
 */

#include <QString>
#include "CodeFilterModel.h"

class CodeFilterProcessor
{
public:
    CodeFilterProcessor() = default;

    // Returns true if decoded satisfies every ENABLED rule in config.
    // A rule that's disabled is skipped entirely (never causes a fail).
    bool passes(const CodeFilterRule &config, const QString &decoded) const;

private:
    static bool passesLength (const CodeFilterRule &c, const QString &s);
    static bool passesStartsWith(const CodeFilterRule &c, const QString &s);
    static bool passesEndsWith  (const CodeFilterRule &c, const QString &s);
    static bool passesInclude   (const CodeFilterRule &c, const QString &s);
    static bool passesExclude   (const CodeFilterRule &c, const QString &s);
    static bool passesDigitOnly (const CodeFilterRule &c, const QString &s);
    static bool passesLetterOnly(const CodeFilterRule &c, const QString &s);
};

#endif // CODE_FILTER_H

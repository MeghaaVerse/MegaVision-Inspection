#include "CodeFilter.h"

// ─────────────────────────────────────────────────────────────────────────────
bool CodeFilterProcessor::passes(const CodeFilterRule &config, const QString &decoded) const
{
    // Doc note carried over from code_filter_model.h: enabling both Digit Only
    // and Letter Only simultaneously would reject everything by definition
    // (no character is both a digit and a letter) — fail loudly here rather
    // than silently prioritizing one, so a misconfigured recipe is obvious
    // instead of quietly always failing/passing.
    if (config.digitOnlyEnabled && config.letterOnlyEnabled)
        return false;

    if (!passesLength(config, decoded))      return false;
    if (!passesStartsWith(config, decoded))  return false;
    if (!passesEndsWith(config, decoded))    return false;
    if (!passesInclude(config, decoded))     return false;
    if (!passesExclude(config, decoded))     return false;
    if (!passesDigitOnly(config, decoded))   return false;
    if (!passesLetterOnly(config, decoded))  return false;

    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
bool CodeFilterProcessor::passesLength(const CodeFilterRule &c, const QString &s)
{
    if (!c.codeLengthEnabled) return true;
    int len = s.length();
    return len >= c.minLength && len <= c.maxLength;
}

bool CodeFilterProcessor::passesStartsWith(const CodeFilterRule &c, const QString &s)
{
    if (!c.startWithEnabled) return true;
    if (c.startWith.isEmpty()) return true;
    return s.startsWith(c.startWith, Qt::CaseSensitive);
}

bool CodeFilterProcessor::passesEndsWith(const CodeFilterRule &c, const QString &s)
{
    if (!c.endWithEnabled) return true;
    if (c.endWith.isEmpty()) return true;
    return s.endsWith(c.endWith, Qt::CaseSensitive);
}

bool CodeFilterProcessor::passesInclude(const CodeFilterRule &c, const QString &s)
{
    if (!c.includeEnabled) return true;
    if (c.include.isEmpty()) return true;
    return s.contains(c.include, Qt::CaseSensitive);
}

bool CodeFilterProcessor::passesExclude(const CodeFilterRule &c, const QString &s)
{
    if (!c.excludeEnabled) return true;
    if (c.exclude.isEmpty()) return true;
    return !s.contains(c.exclude, Qt::CaseSensitive);
}

bool CodeFilterProcessor::passesDigitOnly(const CodeFilterRule &c, const QString &s)
{
    if (!c.digitOnlyEnabled) return true;
    if (s.isEmpty()) return false;
    for (const QChar &ch : s) {
        if (!ch.isDigit()) return false;
    }
    return true;
}

bool CodeFilterProcessor::passesLetterOnly(const CodeFilterRule &c, const QString &s)
{
    if (!c.letterOnlyEnabled) return true;
    if (s.isEmpty()) return false;
    for (const QChar &ch : s) {
        if (!ch.isLetter()) return false;
    }
    return true;
}

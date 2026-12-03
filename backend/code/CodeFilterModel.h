#ifndef CODE_FILTER_MODEL_H
#define CODE_FILTER_MODEL_H

/*  code_filter_model.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  CodeFilterRule — the Hikrobot doc's "Filter Rule" section: seven independent
 *  toggles, each accepting/rejecting a DECODED STRING AS A WHOLE.
 *
 *  This is fundamentally different from OCR's filter/char_filter.h CharFilter,
 *  which assigns an allowed CharType to EACH CHARACTER POSITION and corrects
 *  individual characters (e.g. 'O' -> '0' in a DIGIT slot). Barcode/QR/DataMatrix
 *  payloads aren't fixed-width or position-addressable the way OCR'd part
 *  numbers are — the doc's own demo screenshots confirm this: filters are
 *  whole-string predicates (Start With "http", End With "com/", Include "www",
 *  Exclude "nfon", Digit/Letter Only), not per-position corrections. Hence a
 *  separate model + separate filter/code_filter.h processor, rather than
 *  retrofitting CharFilter.
 *
 *  Every field here is OPT-IN via its own *Enabled flag, matching the doc's
 *  toggle-per-rule UI exactly (Code Length / Start With / End With / Include /
 *  Exclude / Digit Only / Letter Only, each with its own on/off switch).
 *  A decoded code must pass EVERY enabled rule to survive into judging.
 */

#include <QString>
#include <QJsonObject>

// ─────────────────────────────────────────────────────────────────────────────
// CodeFilterRule
// ─────────────────────────────────────────────────────────────────────────────
struct CodeFilterRule
{
    // Code Length — decoded string length must be in [minLength, maxLength]
    bool codeLengthEnabled = false;
    int  minLength = 0;
    int  maxLength = 300;     // doc's slider goes to 300/34 depending on screenshot; 300 is the safe upper bound shown

    // Start With / End With — exact prefix / suffix match
    bool    startWithEnabled = false;
    QString startWith;
    bool    endWithEnabled   = false;
    QString endWith;

    // Include / Exclude — substring must (not) be present anywhere in the string
    bool    includeEnabled = false;
    QString include;
    bool    excludeEnabled = false;
    QString exclude;

    // Digit Only / Letter Only — restricts to numeric-only / alphabetic-only
    // payloads. Per the doc these are mutually exclusive in practice (enabling
    // both would reject everything, same as OCR's ANY-vs-typed slot logic) —
    // CodeFilterProcessor treats "both enabled" as "reject all" rather than
    // silently picking one, so a misconfigured recipe fails loudly instead of
    // quietly doing the wrong thing.
    bool digitOnlyEnabled  = false;
    bool letterOnlyEnabled = false;

    // ── Serialization ─────────────────────────────────────────────────────────
    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("codeLengthEnabled")] = codeLengthEnabled;
        o[QStringLiteral("minLength")]         = minLength;
        o[QStringLiteral("maxLength")]         = maxLength;

        o[QStringLiteral("startWithEnabled")]  = startWithEnabled;
        o[QStringLiteral("startWith")]         = startWith;
        o[QStringLiteral("endWithEnabled")]    = endWithEnabled;
        o[QStringLiteral("endWith")]           = endWith;

        o[QStringLiteral("includeEnabled")]    = includeEnabled;
        o[QStringLiteral("include")]           = include;
        o[QStringLiteral("excludeEnabled")]    = excludeEnabled;
        o[QStringLiteral("exclude")]           = exclude;

        o[QStringLiteral("digitOnlyEnabled")]  = digitOnlyEnabled;
        o[QStringLiteral("letterOnlyEnabled")] = letterOnlyEnabled;
        return o;
    }

    static CodeFilterRule fromJson(const QJsonObject &o)
    {
        CodeFilterRule f;
        f.codeLengthEnabled = o.value(QStringLiteral("codeLengthEnabled")).toBool(false);
        f.minLength         = o.value(QStringLiteral("minLength")).toInt(0);
        f.maxLength         = o.value(QStringLiteral("maxLength")).toInt(300);

        f.startWithEnabled  = o.value(QStringLiteral("startWithEnabled")).toBool(false);
        f.startWith         = o.value(QStringLiteral("startWith")).toString();
        f.endWithEnabled    = o.value(QStringLiteral("endWithEnabled")).toBool(false);
        f.endWith           = o.value(QStringLiteral("endWith")).toString();

        f.includeEnabled    = o.value(QStringLiteral("includeEnabled")).toBool(false);
        f.include           = o.value(QStringLiteral("include")).toString();
        f.excludeEnabled    = o.value(QStringLiteral("excludeEnabled")).toBool(false);
        f.exclude           = o.value(QStringLiteral("exclude")).toString();

        f.digitOnlyEnabled  = o.value(QStringLiteral("digitOnlyEnabled")).toBool(false);
        f.letterOnlyEnabled = o.value(QStringLiteral("letterOnlyEnabled")).toBool(false);
        return f;
    }
};

#endif // CODE_FILTER_MODEL_H

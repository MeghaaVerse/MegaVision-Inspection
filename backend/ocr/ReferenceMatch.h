#ifndef OCR_REFERENCE_MATCH_H
#define OCR_REFERENCE_MATCH_H

/*
 * REFERENCE_CHAR against a LIST of references.
 *
 * The operator types every string a good part may carry, one per line -- the
 * oil-nozzle pipe is marked in three rows ("FoMoCo", the part number, the lot
 * code) and a capture shows only one of them sharply, so any of several strings
 * is correct. A reading passes when it equals one of them.
 *
 * "Equals" ignores letter case and whitespace -- the detector drops and adds
 * spaces ("A451S194B" for "A451S 194 B") -- but every letter, digit and symbol
 * must be there: one missing character fails the part, which is what the check
 * is for.
 *
 * The other rows are still partly visible, so the engine can return extra
 * boxes: faint fragments of a neighbouring row, or the sharp row split in two.
 * The reading therefore passes when a run of CONSECUTIVE detected lines equals
 * a reference, and that run has to contain the most confident line -- the
 * sharpest row is the one being inspected, so a faded row that happens to read
 * correctly cannot pass a part whose sharp row is missing a letter.
 */

#include <QChar>
#include <QRegularExpression>
#include <QString>
#include <QStringList>
#include <vector>

namespace ocr_reference {

// Upper case with every whitespace character removed.
inline QString normalized(const QString &text)
{
    QString out;
    out.reserve(text.size());
    for (const QChar c : text)
        if (!c.isSpace())
            out.append(c.toUpper());
    return out;
}

// The operator's references, one per line, blank lines dropped.
inline QStringList parseList(const QString &text)
{
    QStringList refs;
    static const QRegularExpression lineBreak(QStringLiteral("[\r\n]+"));
    for (const QString &line : text.split(lineBreak))
        if (!normalized(line).isEmpty())
            refs.append(line.trimmed());
    return refs;
}

/*
 * Index into `refs` of the reference the reading matches, or -1.
 *
 * `lines` are the detected boxes in reading order with their confidences
 * (`scores` may be shorter or empty; then no line is preferred). `joined` is
 * the whole reading as the tool reports it -- after the character filter, so a
 * correction the filter makes still counts. `matched` receives the text that
 * matched.
 */
inline int matchIndex(const QStringList &refs,
                      const QString &joined,
                      const std::vector<QString> &lines,
                      const std::vector<float> &scores,
                      QString *matched = nullptr)
{
    QStringList wanted;
    for (const QString &r : refs)
        wanted.append(normalized(r));

    const auto find = [&](const QString &candidate) -> int {
        const QString n = normalized(candidate);
        if (n.isEmpty()) return -1;
        const int at = wanted.indexOf(n);
        if (at >= 0 && matched) *matched = candidate.trimmed();
        return at;
    };

    // The most confident line, when there is more than one to choose from.
    int anchor = -1;
    for (size_t i = 0; i < lines.size() && i < scores.size(); ++i)
        if (anchor < 0 || scores[i] > scores[static_cast<size_t>(anchor)])
            anchor = static_cast<int>(i);

    for (size_t first = 0; first < lines.size(); ++first) {
        QString run;
        for (size_t last = first; last < lines.size(); ++last) {
            if (last > first) run += QLatin1Char(' ');
            run += lines[last];
            const bool holdsAnchor = anchor < 0
                || (static_cast<int>(first) <= anchor && anchor <= static_cast<int>(last));
            if (!holdsAnchor) continue;
            const int at = find(run);
            if (at >= 0) return at;
        }
    }

    // Bypass mode and the character filter both report one whole string.
    return find(joined);
}

} // namespace ocr_reference

#endif // OCR_REFERENCE_MATCH_H

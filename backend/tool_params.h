#pragma once
// ============================================================================
// The parameter table a ported vizbot tool describes itself with (OCR Tool,
// Code Detection). The Tools page builds one settings panel from it, so every
// such tool looks and behaves the same: sections with vizbot's help text,
// numbers / choices / toggles in DetectionFeature::extraParams, texts in
// DetectionFeature::textParams, and rows that appear only when a choice or
// toggle they depend on is set.
// ============================================================================

#include <QString>
#include <QStringList>
#include <QVector>

#include <cmath>

namespace tool_params {

enum class Kind { Number, Choice, Toggle, Text, Lines, Folder };

struct Param {
    Kind kind = Kind::Number;
    int slot = 0;           // index in extraParams (Number/Choice/Toggle) or in the text list
    QString group;          // section it is shown in
    QString label;
    double initial = 0, lo = 0, hi = 0;
    QStringList choices;    // Choice: the options; the stored value is the index
    QVector<int> values;    // Choice, optional: the stored value of each option, when the
                            // options shown are a subset of what recipes store
    QString text;           // Text/Lines/Folder: default value
    int showSlot = -1;      // shown only when extraParams[showSlot] is one of showValues
    QVector<int> showValues;
    QString tip;
};

struct Group {
    QString name;
    QString help;           // vizbot's panel help, shown as the section's tooltip / info
    int enableSlot = -1;    // a toggle that switches the whole section on (e.g. Polar unwrap)
};

// Choice: the stored value of option `index`, and the option holding `stored` (-1 if none).
inline int choiceValue(const Param& p, int index)
{
    return index >= 0 && index < p.values.size() ? p.values[index] : index;
}
inline int choiceIndex(const Param& p, double stored)
{
    const int v = int(std::lround(stored));
    return p.values.isEmpty() ? (v >= 0 && v < p.choices.size() ? v : -1) : p.values.indexOf(v);
}

// Whether a row is shown for the current values.
inline bool isShown(const Param& p, const QVector<double>& numbers)
{
    if (p.showSlot < 0) return true;
    const int v = p.showSlot < numbers.size() ? int(std::lround(numbers[p.showSlot])) : 0;
    return p.showValues.contains(v);
}

} // namespace tool_params

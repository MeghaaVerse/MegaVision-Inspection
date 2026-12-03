#ifndef VIZBOT_OCR_VERIFY_RESULT_STORE_H
#define VIZBOT_OCR_VERIFY_RESULT_STORE_H

/*  VerifyResultStore — the last result per OCR Tool feature.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  The plugin runs on the inspection thread and the Results tab asks over
 *  HTTP, so the two need somewhere to meet. One slot per feature index, last
 *  value wins: an operator looking at the tab wants the part in front of them,
 *  not a history, and keeping a history here would be a memory leak with a
 *  cycle time attached.
 *
 *  Deliberately NOT a field on `features`: that struct is shared with every
 *  other plugin including the released OCR feature, and this work does not get
 *  to widen it.
 */

#include <QJsonObject>

#include <map>
#include <mutex>

namespace verifystore {

inline std::mutex &mutex()
{
    static std::mutex m;
    return m;
}

/* Named `table` and not `slots`: Qt defines `slots` as a macro, so a
 * function of that name does not survive the preprocessor. */
inline std::map<int, QJsonObject> &table()
{
    static std::map<int, QJsonObject> t;
    return t;
}

inline void publish(int featureIndex, const QJsonObject &result)
{
    std::lock_guard<std::mutex> guard(mutex());
    table()[featureIndex] = result;
}

inline QJsonObject last(int featureIndex)
{
    std::lock_guard<std::mutex> guard(mutex());
    const auto found = table().find(featureIndex);
    return found == table().end() ? QJsonObject() : found->second;
}

} // namespace verifystore

#endif // VIZBOT_OCR_VERIFY_RESULT_STORE_H

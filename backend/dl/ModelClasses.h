#ifndef VIZBOT_VISION_DL_MODEL_CLASSES_H
#define VIZBOT_VISION_DL_MODEL_CLASSES_H

#pragma once

// ============================================================================
// ModelClasses - what each class a deep-learning model reports MEANS for the
// part: OK, NOK, or ignored.
// ----------------------------------------------------------------------------
// The model only says "this pixel is class 2". Whether class 2 ("plus", a
// scratch, a label that must be there) fails the part is the operator's call,
// made once per feature when the model is uploaded -- the same choice Qualviz
// offers in its "Asset Download Options" dialog, whose answer it ships as
// class_category_info.json beside the model:
//
//   { "ok_class_ids": [], "nok_class_ids": [1, 2], "ignore_class_ids": [],
//     "id_to_class_name": { "1": "minus", "2": "plus" } }
//
// HOW A MODEL NUMBERS ITS CLASSES DEPENDS ON WHAT KIND OF MODEL IT IS, and
// the table has to be built the model's way or a real class is missing from
// it -- a class the table does not describe FAILS every part that belongs to
// it, with "Class N not assigned", and the operator cannot assign it because
// it is not in the list to assign.
//
//   Numbering::Planes  a segmentation or anomaly mask. The id IS the output
//                      plane, plane 0 is the background, and it is never
//                      listed. A one-plane model (the probability of GOOD)
//                      has a single class, id 1.
//   Numbering::Labels  a classifier. The id is the position in the score
//                      vector the argmax picks, so id 0 is a real class --
//                      "top" in the export above, the first thing the model
//                      was taught. There is no background position.
//
// The feature stores its table as JSON in a text parameter declared with
// tPick="classes", together with the model file it was made for:
//
//   { "model": "/var/lib/vizbot/.../model.onnx",
//     "classes": [ {"id": 1, "name": "minus", "output": "NOK"}, ... ] }
//
// The model path is what keeps a stale table from applying to a new model:
// only the upload command writes the path, so a table naming any other file
// is out of date and the model's own defaults stand instead.
// ============================================================================

#include <QString>
#include <vector>

namespace model_classes {

enum class Output { Ok, Nok, Ignore };

/*
 * What a class id MEANS, which is a property of the model, not of the table.
 * See the header comment: a classifier's class 0 is a class, a segmentation
 * model's plane 0 is the background.
 */
enum class Numbering { Planes, Labels };

struct ClassInfo {
    int id = 0;          // output plane (0 is the background), or score position
    QString name;
    Output output = Output::Nok;
};

struct ClassTable {
    QString model;                    // the model file the table was made for
    std::vector<ClassInfo> classes;   // sorted by id
};

QString outputName(Output output);            // "OK", "NOK", "IGNORE"
Output outputFromName(const QString& name);   // anything unknown is NOK

/*
 * Qualviz's class_category_info.json beside the model. False when there is
 * none or it cannot be read; a class it names but assigns to no list is NOK,
 * which is what Qualviz's own dialog defaults to.
 */
bool readCategoryInfo(const QString& modelPath, std::vector<ClassInfo>* out,
                      Numbering numbering = Numbering::Planes,
                      QString* error = nullptr);

/*
 * Names for a model that came without category info. All NOK, because a class
 * nobody has described yet must not pass a part.
 *
 * Planes: "Class 1".."Class K-1" for K planes, or a single "Defect" for a
 * one-plane model. Labels: "Class 0".."Class K-1" -- every position, none of
 * them a background.
 */
std::vector<ClassInfo> genericClasses(int classCount,
                                      Numbering numbering = Numbering::Planes);

/*
 * How many classes the model's first output carries, read by opening it with
 * ONNX Runtime (decrypting the donor's format first). 0 when it cannot be
 * told.
 *
 * That is dimension 1 either way: [1, K, H, W] for a mask, [1, K] for a
 * classifier's scores. The rank-4 check this started with returned 0 for
 * every classifier, so a classifier uploaded without category info got an
 * EMPTY table and then failed every part as unassigned.
 */
int outputPlanes(const QString& modelPath, QString* error = nullptr);

/*
 * The table a freshly uploaded model starts with: its category info, or
 * generic names for its classes. `numbering` must match the kind of model --
 * the caller knows which feature it was uploaded to.
 */
ClassTable defaultTable(const QString& modelPath,
                        Numbering numbering = Numbering::Planes,
                        QString* error = nullptr);

QString toJson(const ClassTable& table);
bool fromJson(const QString& json, ClassTable* table);

// The text parameter declared with tPick="classes", or -1.
int tableSlot(const std::vector<QString>& tPick);

} // namespace model_classes

#endif // VIZBOT_VISION_DL_MODEL_CLASSES_H

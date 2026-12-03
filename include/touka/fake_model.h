// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — deterministic fake model writer (test infrastructure).
// Produces a structurally valid LAMQ repo (split.json + weights.safetensors)
// with analytically known contents, for loader and backend known-answer tests.
#ifndef TOUKA_FAKE_MODEL_H
#define TOUKA_FAKE_MODEL_H

#include "touka/status.h"

#ifdef __cplusplus
extern "C" {
#endif

touka_status_t touka_fake_model_write(const char *dir);
// Writes a split.json whose file path is "../escape.safetensors" — the loader
// must refuse it (path traversal negative fixture).
touka_status_t touka_fake_model_write_evil(const char *dir);

#ifdef __cplusplus
}
#endif
#endif

// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — built-in CPU tensor backend.
// First complete implementer of the frozen tensor ABI v1 and the REFERENCE
// precision oracle for the A1/A2/A3 consistency ladder (plan v1.1 §1).
#ifndef TOUKA_BACKENDS_CPU_H
#define TOUKA_BACKENDS_CPU_H

#include "touka/status.h"
#include "touka/tensor_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum touka_cpu_mode {
    TOUKA_CPU_MODE_REFERENCE = 0, // fp32 scalar, fixed accumulation order — consistency oracle
    TOUKA_CPU_MODE_NATIVE = 1,    // AVX2/F16C fast path
} touka_cpu_mode_t;

const touka_tensor_ops_t *touka_cpu_backend(void);
touka_status_t touka_cpu_backend_set_mode(touka_cpu_mode_t mode);

#ifdef __cplusplus
}
#endif
#endif

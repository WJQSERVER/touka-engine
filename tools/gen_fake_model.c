// SPDX-License-Identifier: AGPL-3.0-or-later
// Generates a deterministic fake LAMQ model repo for loader/backend tests.
// Usage: touka-gen-fake-model <dir>
#include "touka/fake_model.h"
#include "touka/status.h"
#include "touka/tmpdir.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <dir>\n", argv[0]);
        return 2;
    }
    touka_status_t st = touka_testutil_mkdir(argv[1]);
    if (st != TOUKA_OK) {
        fprintf(stderr, "mkdir failed: %s (%s)\n", argv[1], touka_status_str(st));
        return 1;
    }
    st = touka_fake_model_write(argv[1]);
    if (st != TOUKA_OK) {
        fprintf(stderr, "fake model write failed: %s\n", touka_status_str(st));
        return 1;
    }
    printf("fake model written to %s (split.json + weights.safetensors)\n", argv[1]);
    return 0;
}

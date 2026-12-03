// SPDX-License-Identifier: AGPL-3.0-or-later
// touka CLI entry point. Phase 1 ships `version` and `verify`; the remaining
// subcommands are charter deliverables of later phases (see docs/).
#include "touka/loader.h"
#include "touka/log.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include "touka/version.h"
#include <stdio.h>
#include <string.h>

static int usage(const char *argv0) {
    fprintf(stderr,
            "touka-engine %s — cross-platform heterogeneous LLM inference (C23)\n"
            "\n"
            "usage:\n"
            "  %s version              print version + tensor ABI level\n"
            "  %s verify <model-dir>   open a LAMQ repo, validate structure, list tensors\n"
            "\n"
            "planned (not yet implemented):\n"
            "  run / chat / serve / bench  (Phase 4)\n"
            "  pack                        (Phase 1 W2, test infrastructure)\n",
            touka_version_string(), argv0, argv0);
    return 2;
}

static void print_tensor_shape(const touka_tensor_info_t *t) {
    printf("[");
    for (uint32_t i = 0; i < t->ndim; i++) {
        printf("%s%llu", i > 0 ? "," : "", (unsigned long long)t->shape[i]);
    }
    printf("]");
}

static int cmd_verify(const char *dir) {
    touka_repo_t *repo = nullptr;
    const touka_status_t st = touka_repo_open(dir, &repo);
    if (st != TOUKA_OK) {
        TOUKA_LOGE("repo open failed: %s (%s)", dir, touka_status_str(st));
        return 1;
    }

    printf("repo:            %s\n", dir);
    printf("format_version:  %u\n", touka_repo_format_version(repo));

    const size_t nfiles = touka_repo_file_count(repo);
    printf("files (%zu):\n", nfiles);
    for (size_t i = 0; i < nfiles; i++) {
        const touka_repo_file_t *f = touka_repo_file_at(repo, i);
        printf("  [%zu] %-40s bytes=%-12llu sha256=%.16s%s\n", i, f->rel_path,
               (unsigned long long)f->bytes, f->sha256, f->sha256[0] == '\0' ? "<none>" : "...");
    }

    const size_t ntensors = touka_repo_tensor_count(repo);
    printf("tensors (%zu):\n", ntensors);
    for (size_t i = 0; i < ntensors; i++) {
        const touka_tensor_info_t *t = touka_repo_tensor_at(repo, i);
        printf("  %-28s %-5s ", t->name, t->dtype);
        print_tensor_shape(t);
        printf("  %llu B @file[%u]\n", (unsigned long long)(t->data_end - t->data_begin),
               t->file_index);
    }
    printf("ok: %zu tensors validated\n", ntensors);

    touka_repo_close(repo);
    return 0;
}

int main(int argc, char **argv) {
    touka_log_set_level(TOUKA_LOG_INFO);

    if (argc < 2) {
        return usage(argv[0]);
    }
    const char *cmd = argv[1];

    if (strcmp(cmd, "version") == 0) {
        printf("touka-engine %s (tensor ABI v%u)\n", touka_version_string(),
               (unsigned)TOUKA_TENSOR_ABI_VERSION);
        return 0;
    }
    if (strcmp(cmd, "verify") == 0) {
        if (argc != 3) {
            return usage(argv[0]);
        }
        return cmd_verify(argv[2]);
    }

    TOUKA_LOGE("command '%s' is not implemented in the Phase 1 skeleton", cmd);
    return usage(argv[0]);
}

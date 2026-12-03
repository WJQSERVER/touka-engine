// SPDX-License-Identifier: AGPL-3.0-or-later
// touka CLI entry point. Phase 1 ships `version` and `verify`; the remaining
// subcommands are charter deliverables of later phases (see docs/).
#include "touka/backend_loader.h"
#include "touka/loader.h"
#include "touka/log.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include "touka/version.h"
#include <stdio.h>
#include <string.h>

// src/app/cmd_ladder.c — `touka ladder` subcommand (A3 ladder + gemv bench).
int touka_cmd_ladder(int argc, char **argv);

// src/app/cmd_serve.c — `touka serve` (HTTP/1.1 + SSE, Phase 4).
int touka_cmd_serve(int argc, char **argv);

static int usage(const char *argv0) {
    fprintf(stderr,
            "touka-engine %s — cross-platform heterogeneous LLM inference (C23)\n"
            "\n"
            "usage:\n"
            "  %s version              print version + tensor ABI level\n"
            "  %s verify <model-dir>   open a LAMQ repo, validate structure, list tensors\n"
            "  %s backends [plugin]    probe NVIDIA driver; optionally test-load a plugin\n"
            "  %s ladder <plugin> [M] [K] [rounds]\n"
            "                          A3 consistency ladder + gemv baseline vs CPU oracle\n"
            "\n"
            "  %s serve [--port N] [--model NAME]\n"
            "                          HTTP/1.1 + SSE API (/v1/chat/completions, /v1/models)\n"
            "\n"
            "planned (not yet implemented):\n"
            "  run / chat / bench        (Phase 4)\n"
            "  pack                      (Phase 1 W2, test infrastructure)\n",
            touka_version_string(), argv0, argv0, argv0, argv0, argv0);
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
    if (strcmp(cmd, "backends") == 0) {
        bool nv = false;
        const touka_status_t st = touka_backend_probe_nvidia(&nv);
        if (st != TOUKA_OK) {
            TOUKA_LOGE("nvidia probe failed: %s", touka_status_str(st));
            return 1;
        }
        printf("nvidia driver (%s): %s\n", touka_backend_cuda_driver_name(),
               nv ? "available -> tensor ops route to the CUDA plugin" : "absent -> Vulkan/CPU base");
        // Optional explicit plugin load check: touka backends <plugin-path>
        if (argc == 3) {
            const touka_tensor_ops_t *ops = nullptr;
            const touka_status_t lst = touka_backend_load(argv[2], &ops);
            if (lst != TOUKA_OK) {
                TOUKA_LOGE("plugin load failed: %s (%s)", argv[2], touka_status_str(lst));
                return 1;
            }
            touka_caps_t caps;
            ops->get_caps(&caps);
            printf("plugin: %s (abi v%u, backend=%s, arch=%s, streams=%u)\n", argv[2],
                   (unsigned)ops->abi_version, caps.backend_name, caps.arch_name,
                   (unsigned)caps.max_streams);
        }
        return 0;
    }

    if (strcmp(cmd, "ladder") == 0) {
        return touka_cmd_ladder(argc, argv);
    }
    if (strcmp(cmd, "serve") == 0) {
        return touka_cmd_serve(argc, argv);
    }

    TOUKA_LOGE("command '%s' is not implemented in the Phase 1 skeleton", cmd);
    return usage(argv[0]);
}

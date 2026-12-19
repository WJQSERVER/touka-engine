import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

test = r'''
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "touka/json_scan.h"
#include "touka/pal.h"
int main(void) {
    const char *path = "/content/touka-engine/converted/split.json";
    void *jmap = nullptr; size_t jlen = 0;
    if (touka_pal_map_file_ro(path, &jmap, &jlen) != 0) {
        printf("map FAIL\n"); return 1;
    }
    touka_json_span_t doc = {jmap, jlen};
    touka_status_t st = touka_json_validate(doc);
    printf("1 validate: %s\n", touka_status_str(st));
    touka_json_span_t v;
    st = touka_json_obj_get(doc, "format_version", &v);
    printf("2 fv get: %s\n", touka_status_str(st));
    uint64_t fv = 0;
    if (st == 0) { st = touka_json_u64(v, &fv); printf("3 fv u64: %s (%llu)\n", touka_status_str(st), (unsigned long long)fv); }
    st = touka_json_obj_get(doc, "files", &v);
    printf("4 files get: %s\n", touka_status_str(st));
    size_t nf = 0;
    st = touka_json_arr_count(v, &nf);
    printf("5 arr_count: %s (%zu)\n", touka_status_str(st), nf);
    // walk all elements: path/bytes/sha256
    int bad = 0;
    for (size_t i = 0; i < nf; i++) {
        touka_json_span_t elem;
        if (touka_json_arr_at(v, i, &elem) != 0) { printf("6 arr_at(%zu) FAIL\n", i); bad=1; break; }
        if (touka_json_obj_get(elem, "path", &v) != 0) { printf("7 path(%zu) FAIL\n", i); bad=1; break; }
        char rel[256];
        if (touka_json_str(v, rel, sizeof(rel), nullptr) != 0) { printf("8 str(%zu) FAIL\n", i); bad=1; break; }
        if (touka_json_obj_get(elem, "bytes", &v) != 0) { printf("9 bytes(%zu) FAIL\n", i); bad=1; break; }
        uint64_t fb = 0;
        if (touka_json_u64(v, &fb) != 0) { printf("10 u64(%zu) FAIL\n", i); bad=1; break; }
    }
    if (!bad) printf("11 all %zu elements OK\n", nf);
    return 0;
}
'''
open("/tmp/repo_steps.c","w").write(test)
print(sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
         "clang-23 -std=c23 -O1 -g -Iinclude /tmp/repo_steps.c src/loader/json_scan.c src/util/status.c src/pal/pal_posix.c -o /tmp/repo_steps 2>&1 | head -4"))
print(sh("/tmp/repo_steps 2>&1 | tail -8"))

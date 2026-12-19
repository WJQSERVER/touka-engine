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
    if (touka_pal_map_file_ro(path, &jmap, &jlen) != 0) { printf("map FAIL\n"); return 1; }
    touka_json_span_t doc = {jmap, jlen};
    printf("1 validate: %s\n", touka_status_str(touka_json_validate(doc)));
    touka_json_span_t v;
    touka_status_t st = touka_json_obj_get(doc, "files", &v);
    printf("2 files get: %s\n", touka_status_str(st));
    size_t nf = 0;
    st = touka_json_arr_count(v, &nf);
    printf("3 count: %s (%zu)\n", touka_status_str(st), nf);
    touka_json_span_t files = v;   // keep the array span separate
    int bad = 0;
    for (size_t i = 0; i < nf && !bad; i++) {
        touka_json_span_t elem;
        if (touka_json_arr_at(files, i, &elem) != 0) { printf("4 arr_at(%zu) FAIL\n", i); bad=1; break; }
        touka_json_span_t pv, bv, sv;
        if (touka_json_obj_get(elem, "path", &pv) != 0) { printf("5 path(%zu)\n", i); bad=1; break; }
        char rel[256];
        if (touka_json_str(pv, rel, sizeof(rel), nullptr) != 0) { printf("6 str(%zu)\n", i); bad=1; break; }
        if (touka_json_obj_get(elem, "bytes", &bv) != 0) { printf("7 bytes(%zu)\n", i); bad=1; break; }
        uint64_t fb = 0;
        if (touka_json_u64(bv, &fb) != 0) { printf("8 u64(%zu)\n", i); bad=1; break; }
        if (touka_json_obj_get(elem, "sha256", &sv) == 0) {
            char sha[65];
            if (touka_json_str(sv, sha, sizeof(sha), nullptr) != 0) { printf("9 sha str(%zu)\n", i); bad=1; break; }
        }
    }
    if (!bad) printf("10 ALL %zu elements OK\n", nf);
    return 0;
}
'''
open("/tmp/repo_steps2.c","w").write(test)
print(sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
         "clang-23 -std=c23 -O1 -g -Iinclude /tmp/repo_steps2.c src/loader/json_scan.c src/util/status.c src/pal/pal_posix.c -o /tmp/repo_steps2 2>&1 | head -4"))
print(sh("/tmp/repo_steps2 2>&1 | tail -6"))

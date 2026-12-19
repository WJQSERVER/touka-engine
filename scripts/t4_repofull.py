import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# full loader-linked step test: replicate repo_open INCLUDING parse_files_array
# by calling touka_repo_open directly and printing the loader's own LOGE lines
test = r'''
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include "touka/loader.h"
int main(void) {
    touka_repo_t *repo = nullptr;
    touka_status_t st = touka_repo_open("/content/touka-engine/converted", &repo);
    printf("repo_open -> %s\n", touka_status_str(st));
    if (repo != nullptr) {
        printf("repo mapped OK\n");
    }
    return 0;
}
'''
open("/tmp/repo_full.c","w").write(test)
print(sh("cd /content/touka-engine && git fetch --depth 1 origin main && git reset --hard FETCH_HEAD >/dev/null && export PATH=/tmp/llvm23/bin:$PATH && "
         "clang-23 -std=c23 -O1 -g -Iinclude /tmp/repo_full.c src/loader/loader.c "
         "src/loader/json_scan.c src/loader/tokenizer.c src/util/*.c src/pal/pal_posix.c "
         "-lm -lpthread -o /tmp/repo_full 2>&1 | head -4"))
print(sh("/tmp/repo_full > /tmp/repo_full.out 2>&1; cat /tmp/repo_full.out | grep dbg | head -30; tail -2 /tmp/repo_full.out"))

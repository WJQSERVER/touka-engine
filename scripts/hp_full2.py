import subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

# regenerate /tmp/hp_cb.c + compile + run, all server-side
test = r'''
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include "touka/json_scan.h"
static uint64_t read_le64(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static size_t dtype_size(const char *d) {
    if (!strcmp(d, "U8") || !strcmp(d, "I8")) return 1;
    if (!strcmp(d, "F16") || !strcmp(d, "BF16")) return 2;
    if (!strcmp(d, "U32") || !strcmp(d, "I32") || !strcmp(d, "F32")) return 4;
    return 0;
}
static bool cb(void *ud, touka_json_span_t key, touka_json_span_t val) {
    (void)ud;
    if (key.n < 2 || key.p[0] != '"') { printf("cb: key format\n"); return false; }
    size_t klen = key.n - 2;
    const char *kn = key.p + 1;
    char name[128];
    memcpy(name, kn, klen > 127 ? 127 : klen); name[klen > 127 ? 127 : klen] = 0;
    touka_json_span_t v;
    if (touka_json_obj_get(val, "dtype", &v) != 0) { printf("cb %s: dtype get FAIL\n", name); return false; }
    char dtype[8];
    if (touka_json_str(v, dtype, sizeof(dtype), nullptr) != 0) { printf("cb %s: dtype str FAIL\n", name); return false; }
    size_t dtsz = dtype_size(dtype);
    if (dtsz == 0) { printf("cb %s: dtype_size 0 (%s)\n", name, dtype); return false; }
    if (touka_json_obj_get(val, "shape", &v) != 0) { printf("cb %s: shape get FAIL\n", name); return false; }
    size_t nd = 0;
    if (touka_json_arr_count(v, &nd) != 0 || nd == 0 || nd > 8) { printf("cb %s: shape count FAIL (%zu)\n", name, nd); return false; }
    uint64_t dims[8] = {0};
    for (size_t i = 0; i < nd; i++) {
        touka_json_span_t dv;
        if (touka_json_arr_at(v, i, &dv) != 0 || touka_json_u64(dv, &dims[i]) != 0) {
            printf("cb %s: dim %zu FAIL\n", name, i); return false;
        }
    }
    if (touka_json_obj_get(val, "data_offsets", &v) != 0) { printf("cb %s: offsets get FAIL\n", name); return false; }
    size_t noff = 0;
    if (touka_json_arr_count(v, &noff) != 0 || noff != 2) { printf("cb %s: offsets count FAIL\n", name); return false; }
    uint64_t off[2] = {0, 0};
    for (size_t i = 0; i < 2; i++) {
        touka_json_span_t ov;
        if (touka_json_arr_at(v, i, &ov) != 0 || touka_json_u64(ov, &off[i]) != 0) {
            printf("cb %s: off %zu FAIL\n", name, i); return false;
        }
    }
    if (off[0] > off[1]) { printf("cb %s: off[0]>off[1]\n", name); return false; }
    uint64_t numel = 1;
    for (size_t i = 0; i < nd; i++) {
        if (dims[i] != 0 && numel > (uint64_t)-1 / dims[i]) { printf("cb %s: numel overflow\n", name); return false; }
        numel *= dims[i];
    }
    if (numel != 0 && numel > (uint64_t)-1 / dtsz) { printf("cb %s: expected overflow\n", name); return false; }
    uint64_t expected = numel * dtsz;
    if (expected != off[1] - off[0]) {
        printf("cb %s: EXPECTED MISMATCH %llu != %llu (dtype %s)\n", name,
               (unsigned long long)expected, (unsigned long long)(off[1]-off[0]), dtype);
        return false;
    }
    return true;
}
int main(void) {
    FILE *f = fopen("/content/touka-engine/converted/head_packed.safetensors", "rb");
    if (!f) { printf("no file\n"); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { printf("read fail\n"); return 1; }
    fclose(f);
    uint64_t hlen = read_le64((const unsigned char *)buf);
    printf("file %ld header %llu data_base %llu\n", sz, (unsigned long long)hlen,
           (unsigned long long)(8 + hlen));
    touka_json_span_t hdr = {buf + 8, (size_t)hlen};
    touka_status_t st = touka_json_obj_foreach(hdr, nullptr, cb);
    printf("foreach -> %s\n", touka_status_str(st));
    return 0;
}
'''
open("/tmp/hp_cb2.c","w").write(test)
print(sh("cd /content/touka-engine && export PATH=/tmp/llvm23/bin:$PATH && "
         "clang-23 -std=c23 -O1 -g -Iinclude /tmp/hp_cb2.c src/loader/json_scan.c src/util/status.c -o /tmp/hp_cb2 2>&1 | head -4"))
print(sh("/tmp/hp_cb2 > /tmp/hp_out2.txt 2>&1; grep -E 'MISMATCH|FAIL|overflow|foreach' /tmp/hp_out2.txt | tail -8"))

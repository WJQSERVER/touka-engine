// SPDX-License-Identifier: AGPL-3.0-or-later
// Byte-level BPE tokenizer implementation (see header for scope).
#include "touka/tokenizer_bpe.h"
#include "touka/log.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Forward map: byte -> unicode codepoint (built once).
static uint32_t sByteToUni[256];
static bool sTablesInit = false;

static void init_tables(void) {
    if (sTablesInit) return;
    for (int i = 0; i < 256; i++) sByteToUni[i] = 0;
    // canonical GPT-2 byte-encoder rule:
    //   bs = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    //   cs = bs[:]; n=0; for b in 0..255: if b not in bs: bs.append(b); cs.append(256+n); n++
    uint32_t bs[256], cs[256];
    uint32_t n = 0, count = 0;
    for (uint32_t b = 33; b < 127 && count < 256; b++) { bs[count] = b; cs[count] = b; count++; }
    for (uint32_t b = 161; b < 173 && count < 256; b++) { bs[count] = b; cs[count] = b; count++; }
    for (uint32_t b = 174; b < 256 && count < 256; b++) { bs[count] = b; cs[count] = b; count++; }
    for (uint32_t b = 0; b < 256 && count < 256; b++) {
        bool in = false;
        for (uint32_t i = 0; i < count; i++) { if (bs[i] == b) { in = true; break; } }
        if (!in) { bs[count] = b; cs[count] = 256u + n; n++; count++; }
    }
    for (uint32_t i = 0; i < 256; i++) sByteToUni[bs[i]] = cs[i];
    sTablesInit = true;
}

// Decode a JSON string literal (handles \" \\ \/ \n \t \r \uXXXX minimal).
static size_t json_unescape(const char *in, size_t in_len, char *out, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; i < in_len && o + 1 < cap; i++) {
        char c = in[i];
        if (c == '\\' && i + 1 < in_len) {
            i++;
            char e = in[i];
            switch (e) {
            case 'n': out[o++] = '\n'; break;
            case 't': out[o++] = '\t'; break;
            case 'r': out[o++] = '\r'; break;
            case '"': out[o++] = '"'; break;
            case '\\': out[o++] = '\\'; break;
            case '/': out[o++] = '/'; break;
            case 'u': {
                if (i + 4 < in_len) {
                    char hex[5] = {in[i+1], in[i+2], in[i+3], in[i+4], 0};
                    const uint32_t cp = (uint32_t)strtoul(hex, nullptr, 16);
                    i += 4;
                    // UTF-8 encode (BMP only; surrogate pairs are rare in vocabs)
                    if (cp < 0x80) out[o++] = (char)cp;
                    else if (cp < 0x800) {
                        out[o++] = (char)(0xC0 | (cp >> 6));
                        if (o + 1 < cap) out[o++] = (char)(0x80 | (cp & 0x3F));
                    } else {
                        out[o++] = (char)(0xE0 | (cp >> 12));
                        if (o + 1 < cap) out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        if (o + 1 < cap) out[o++] = (char)(0x80 | (cp & 0x3F));
                    }
                }
                break;
            }
            default: out[o++] = e; break;
            }
        } else {
            out[o++] = c;
        }
    }
    out[o] = 0;
    return o;
}

struct touka_tok_bpe {
    char **tokens;      // id -> vocab string (raw, as stored in the JSON)
    uint32_t vocab_size;
};

touka_status_t touka_tok_bpe_load(const char *path, touka_tok_bpe_t **out) {
    if (path == nullptr || out == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        return TOUKA_ERR_IO;
    }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (1L << 30)) {
        fclose(f);
        return TOUKA_ERR_FORMAT;
    }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (buf == nullptr) {
        fclose(f);
        return TOUKA_ERR_NOMEM;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return TOUKA_ERR_IO;
    }
    buf[sz] = 0;
    fclose(f);

    const char *vocab = strstr(buf, "\"vocab\"");
    if (vocab == nullptr) {
        free(buf);
        return TOUKA_ERR_FORMAT;
    }
    const char *brace = strchr(vocab, '{');
    if (brace == nullptr) {
        free(buf);
        return TOUKA_ERR_FORMAT;
    }

    // Find the max id first (vocab entries are not ordered).
    uint32_t max_id = 0;
    {
        const char *p = brace + 1;
        while (*p && *p != '}') {
            if (*p == '"') {
                const char *key_end = strchr(p + 1, '"');
                if (key_end == nullptr) break;
                const char *colon = strchr(key_end + 1, ':');
                if (colon == nullptr) break;
                const uint32_t id = (uint32_t)strtoul(colon + 1, nullptr, 10);
                if (id > max_id) max_id = id;
                p = key_end + 1;
            }
            p++;
        }
    }

    touka_tok_bpe_t *tk = (touka_tok_bpe_t *)calloc(1, sizeof(*tk));
    if (tk == nullptr) {
        free(buf);
        return TOUKA_ERR_NOMEM;
    }
    tk->vocab_size = max_id + 1;
    tk->tokens = (char **)calloc(tk->vocab_size, sizeof(char *));
    if (tk->tokens == nullptr) {
        free(tk);
        free(buf);
        return TOUKA_ERR_NOMEM;
    }

    init_tables();

    // second pass: store each token string
    const char *p = brace + 1;
    uint32_t stored = 0;
    while (*p && *p != '}') {
        if (*p == '"') {
            const char *key = p + 1;
            const char *key_end = strchr(key, '"');
            if (key_end == nullptr) break;
            const char *colon = strchr(key_end + 1, ':');
            if (colon == nullptr) break;
            const uint32_t id = (uint32_t)strtoul(colon + 1, nullptr, 10);
            if (id < tk->vocab_size && tk->tokens[id] == nullptr) {
                const size_t klen = (size_t)(key_end - key);
                char *s = (char *)malloc(klen + 1);
                if (s == nullptr) break;
                json_unescape(key, klen, s, klen + 1);
                tk->tokens[id] = s;
                stored++;
            }
            p = key_end + 1;
        }
        p++;
    }
    free(buf);
    if (stored == 0) {
        touka_tok_bpe_free(tk);
        return TOUKA_ERR_FORMAT;
    }
    TOUKA_LOGI("tokenizer: %u vocab entries loaded", stored);
    *out = tk;
    return TOUKA_OK;
}

void touka_tok_bpe_free(touka_tok_bpe_t *tk) {
    if (tk == nullptr) return;
    for (uint32_t i = 0; i < tk->vocab_size; i++) {
        free(tk->tokens[i]);
    }
    free(tk->tokens);
    free(tk);
}

uint32_t touka_tok_bpe_vocab_size(const touka_tok_bpe_t *tk) {
    return tk != nullptr ? tk->vocab_size : 0u;
}

size_t touka_tok_bpe_decode(const touka_tok_bpe_t *tk, int32_t id, char *out, size_t cap) {
    if (tk == nullptr || id < 0 || (uint32_t)id >= tk->vocab_size || out == nullptr || cap == 0) {
        return 0;
    }
    const char *tok = tk->tokens[id];
    if (tok == nullptr) {
        return 0;
    }
    // byte-level inverse: map each unicode char in the token back to its byte
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)tok; *p && o + 1 < cap; ) {
        // decode one UTF-8 sequence
        uint32_t cp = 0;
        const unsigned char c = *p;
        size_t len = 1;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        for (size_t k = 1; k < len && p[k]; k++) {
            cp = (cp << 6) | (p[k] & 0x3F);
        }
        p += len;
        // inverse byte map
        bool found = false;
        for (uint32_t b = 0; b < 256; b++) {
            if (sByteToUni[b] == cp) {
                out[o++] = (char)b;
                found = true;
                break;
            }
        }
        if (!found && o + 1 < cap) {
            out[o++] = '?'; // unmapped (should not happen for a valid vocab)
        }
    }
    out[o] = 0;
    return o;
}

size_t touka_tok_bpe_encode(const touka_tok_bpe_t *tk, const char *text, size_t text_len,
                            int32_t *ids, size_t ids_cap) {
    if (tk == nullptr || text == nullptr || ids == nullptr || ids_cap == 0) {
        return 0;
    }
    init_tables();
    size_t n = 0;
    size_t pos = 0;
    while (pos < text_len && n < ids_cap) {
        // greedy longest match over the vocab
        size_t best_len = 0;
        int32_t best_id = -1;
        const size_t max_try = text_len - pos < 64u ? text_len - pos : 64u;
        // build the byte-level encoding of the candidate prefix on the fly
        char cand[256];
        for (size_t l = max_try; l >= 1; l--) {
            if (l > sizeof(cand)) continue;
            // byte-level encode text[pos..pos+l)
            size_t ce = 0;
            for (size_t i = 0; i < l && ce + 4 < sizeof(cand); i++) {
                const uint32_t cp = sByteToUni[(unsigned char)text[pos + i]];
                if (cp < 0x80) cand[ce++] = (char)cp;
                else if (cp < 0x800) {
                    cand[ce++] = (char)(0xC0 | (cp >> 6));
                    cand[ce++] = (char)(0x80 | (cp & 0x3F));
                } else {
                    cand[ce++] = (char)(0xE0 | (cp >> 12));
                    cand[ce++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    cand[ce++] = (char)(0x80 | (cp & 0x3F));
                }
            }
            cand[ce] = 0;
            // look it up
            for (uint32_t id = 0; id < tk->vocab_size; id++) {
                if (tk->tokens[id] != nullptr && strcmp(tk->tokens[id], cand) == 0) {
                    best_len = l;
                    best_id = (int32_t)id;
                    break;
                }
            }
            if (best_id >= 0) break;
        }
        if (best_id < 0) {
            // single-byte fallback
            const uint32_t cp = sByteToUni[(unsigned char)text[pos]];
            char one[8];
            size_t ce = 0;
            if (cp < 0x80) one[ce++] = (char)cp;
            else if (cp < 0x800) {
                one[ce++] = (char)(0xC0 | (cp >> 6));
                one[ce++] = (char)(0x80 | (cp & 0x3F));
            } else {
                one[ce++] = (char)(0xE0 | (cp >> 12));
                one[ce++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                one[ce++] = (char)(0x80 | (cp & 0x3F));
            }
            one[ce] = 0;
            best_id = -1;
            for (uint32_t id = 0; id < tk->vocab_size; id++) {
                if (tk->tokens[id] != nullptr && strcmp(tk->tokens[id], one) == 0) {
                    best_id = (int32_t)id;
                    break;
                }
            }
            best_len = 1;
            if (best_id < 0) best_id = 0; // unk
        }
        ids[n++] = best_id;
        pos += best_len;
    }
    return n;
}
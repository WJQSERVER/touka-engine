// SPDX-License-Identifier: AGPL-3.0-or-later
// End-to-end SSE test: binds the real server on a loopback port, sends real
// HTTP requests over a socket, and checks the frames come back correctly.
// Usage: touka-sse-smoke [port]
#define _GNU_SOURCE
#include "touka/sse_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t tok(void *ctx, char *out, size_t cap) {
    (void)ctx;
    // Deterministic and stateless: the smoke test forks the server, so a
    // counter would be consumed in the child before the parent resets it.
    const char *p = "ab";
    const size_t n = strlen(p) < cap ? strlen(p) : cap;
    memcpy(out, p, n);
    return n;
}

static int exchange(uint16_t port, const char *req, char *resp, size_t cap) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    struct timeval tv;
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) {
        close(fd);
        return -1;
    }
    if (send(fd, req, strlen(req), 0) < 0) {
        close(fd);
        return -1;
    }
    shutdown(fd, SHUT_WR); // server answers one request per connection
    size_t got = 0;
    for (;;) {
        const ssize_t r = recv(fd, resp + got, cap - got - 1, 0);
        if (r <= 0) {
            break;
        }
        got += (size_t)r;
        if (got >= 4 && strstr(resp, "[DONE]") != nullptr) {
            break;
        }
        if (got >= 4 && strstr(resp, "\"content\":\"touka\"") != nullptr) {
            break;
        }
        if (got == cap - 1) {
            break;
        }
    }
    resp[got] = 0;
    close(fd);
    return (int)got;
}

int main(int argc, char **argv) {
    const uint16_t port = argc > 1 ? (uint16_t)atoi(argv[1]) : (uint16_t)18099;
    touka_sse_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = port;
    cfg.model_name = "test-model";
    cfg.next_token = tok;
    // serve in a child so the test can drive requests itself
    const pid_t pid = fork();
    if (pid == 0) {
        touka_sse_serve(&cfg);
        _exit(0);
    }
    usleep(200000); // let the listener come up

    int fails = 0;
    char resp[262144];

    {
        const int n = exchange(port, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n", resp,
                               sizeof(resp));
        if (n <= 0 || strstr(resp, "test-model") == nullptr) {
            printf("FAIL /v1/models: %s\n", n > 0 ? resp : "(no response)");
            fails++;
        } else {
            printf("PASS /v1/models\n");
        }
    }
    {
        const int n =
            exchange(port, "GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n", resp, sizeof(resp));
        if (n <= 0 || strstr(resp, "\"status\":\"ok\"") == nullptr) {
            printf("FAIL /healthz\n");
            fails++;
        } else {
            printf("PASS /healthz\n");
        }
    }
    {
        const char *req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            "Content-Length: 37\r\n\r\n{\"model\":\"test-model\",\"stream\":false}";
        const int n = exchange(port, req, resp, sizeof(resp));
        if (n <= 0 || strstr(resp, "chat.completion") == nullptr ||
            strstr(resp, "ababab") == nullptr) {
            printf("FAIL /v1/chat/completions (non-stream): %s\n", n > 0 ? resp : "(none)");
            fails++;
        } else {
            printf("PASS /v1/chat/completions (non-stream)\n");
        }
    }
    {
        const char *req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            "Content-Length: 36\r\n\r\n{\"model\":\"test-model\",\"stream\":true}";
        const int n = exchange(port, req, resp, sizeof(resp));
        if (n <= 0 || strstr(resp, "text/event-stream") == nullptr ||
            strstr(resp, "chat.completion.chunk") == nullptr ||
            strstr(resp, "[DONE]") == nullptr || strstr(resp, "\"content\":\"ab\"") == nullptr) {
            printf("FAIL /v1/chat/completions (SSE): %s\n", n > 0 ? resp : "(none)");
            fails++;
        } else {
            printf("PASS /v1/chat/completions (SSE)\n");
        }
    }
    {
        const int n = exchange(port, "GET /nope HTTP/1.1\r\nHost: x\r\n\r\n", resp, sizeof(resp));
        if (n <= 0 || strstr(resp, "404") == nullptr) {
            printf("FAIL 404 handling\n");
            fails++;
        } else {
            printf("PASS 404 handling\n");
        }
    }

    kill(pid, 9);
    (void)waitpid(pid, nullptr, 0);
    printf("sse smoke: %s\n", fails == 0 ? "ALL PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}
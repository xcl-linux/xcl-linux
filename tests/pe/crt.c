// link: ucrt
// The C runtime from ucrtbase (api-ms-win-crt-*), as a title imports it:
// formatting, parsing, strings, math, time, files and folders, the
// environment, argv, atexit, threads and the thread pool.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <locale.h>
#include <direct.h>
#include <process.h>
#include <wchar.h>
#include <windows.h>

static void at1(void) { printf("atexit 1\n"); }
static void at2(void) { printf("atexit 2\n"); }

static int cmp_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

static unsigned __stdcall worker(void *p) {
    unsigned s = 0;
    for (unsigned i = 1; i <= (unsigned)(size_t)p; i++) s += i;
    return s;
}

static volatile LONG pool_count;
static void CALLBACK work_cb(PTP_CALLBACK_INSTANCE i, PVOID ctx, PTP_WORK w) {
    (void)i; (void)ctx; (void)w;
    InterlockedIncrement(&pool_count);
}

static void CALLBACK timer_cb(PTP_CALLBACK_INSTANCE i, PVOID ctx, PTP_TIMER t) {
    (void)i; (void)t;
    SetEvent((HANDLE)ctx);
}

int main(int argc, char **argv) {
    char b[8], b2[64];
    wchar_t w[32];
    int a, r, n;
    double d;
    char s[16], *e;

    atexit(at1);
    atexit(at2);
    printf("locale %s\n", setlocale(LC_ALL, "C"));
    printf("argc %d [%s] [%s]\n", argc, argc > 1 ? argv[1] : "", argc > 2 ? argv[2] : "");

    printf("%d|%5d|%-5d|%05d|%+d|%x|%#X|%o|%u\n", 42, 42, 42, 42, 42, 255, 255, 8, 3000000000u);
    printf("%lld|%I64d|%zu|%ld\n", -9223372036854775807LL - 1, 1234567890123LL, (size_t)77, -5L);
    printf("%.3f|%e|%g|%g|%10.2f|%a\n", 3.14159, 12345.678, 0.0001, 1e20, -2.5, 1.5);
    printf("%s|%.3s|%8s|%-8s|%c|%ls|%S\n", "hello", "hello", "hi", "hi", 'x', L"wide", L"cap");
    n = snprintf(b, sizeof b, "%s", "truncate me");
    printf("%d [%s]\n", n, b);
    n = _snprintf_s(b, sizeof b, _TRUNCATE, "%s", "abcdefghij");
    printf("%d [%s]\n", n, b);
    swprintf(w, 32, L"%d-%s", 5, L"x");
    printf("%ls\n", w);

    r = sscanf("12 word 3.5", "%d %15s %lf", &a, s, &d);
    printf("%d %d %s %.1f\n", r, a, s, d);
    r = sscanf("0x1f,rest", "%x,%15s", &a, s);
    printf("%d %d %s\n", r, a, s);
    r = sscanf_s("abc 7", "%s %d", s, (unsigned)sizeof s, &a);
    printf("%d %s %d\n", r, s, a);

    {
        long l = strtol("  -77abc", &e, 10);
        printf("%ld %s %lu %lld %d %.1f\n", l, e, strtoul("ff", NULL, 16), strtoll("123456789012", NULL, 10),
               atoi("42"), atof("2.5"));
    }
    {
        int v[] = {5, 3, 9, 1, 7};
        qsort(v, 5, sizeof v[0], cmp_int);
        printf("%d %d %d %d %d\n", v[0], v[1], v[2], v[3], v[4]);
    }
    strcpy_s(s, sizeof s, "abc");
    strcat_s(s, sizeof s, "def");
    printf("%s %zu %d %d\n", s, strlen(s), _stricmp("ABC", "abd") < 0, strncmp("abc", "abd", 2));

    printf("%.4f %.4f %.4f %.1f %d\n", sqrt(2.0), sin(1.0), pow(2.0, 10.0), floor(-1.5), (int)lround(2.5));

    {
        time_t t = 1796391906;
        struct tm g;
        gmtime_s(&g, &t);
        strftime(b2, sizeof b2, "%Y-%m-%d %H:%M:%S %A", &g);
        printf("%s %lld\n", b2, (long long)_mkgmtime(&g));
    }

    {
        FILE *f = fopen("crt_test.txt", "w");
        long sz;
        char line[32];
        fprintf(f, "line1\nline2\n");
        fclose(f);
        f = fopen("crt_test.txt", "rb");
        fseek(f, 0, SEEK_END);
        sz = ftell(f);
        fclose(f);
        f = fopen("crt_test.txt", "r");
        fgets(line, sizeof line, f);
        printf("binary %ld text %s", sz, line);
        fgets(line, sizeof line, f);
        printf("then %s", line);
        printf("eof %d\n", fgetc(f) == EOF && feof(f));
        fclose(f);
        printf("remove %d\n", remove("crt_test.txt"));
        f = fopen("crt_test.txt", "r");
        printf("reopen %s errno %d %s\n", f ? "found" : "null", errno, strerror(errno));
    }

    {
        WIN32_FIND_DATAA fd;
        HANDLE h;
        FILE *f;
        printf("mkdir %d\n", _mkdir("crt_dir"));
        f = fopen("crt_dir\\b.txt", "w"); fclose(f);
        f = fopen("CRT_DIR\\a.txt", "w"); fclose(f);
        f = fopen("crt_dir\\c.bin", "w"); fclose(f);
        h = FindFirstFileA("crt_dir\\*.txt", &fd);
        printf("found");
        if (h != INVALID_HANDLE_VALUE) {
            do printf(" %s", fd.cFileName); while (FindNextFileA(h, &fd));
            FindClose(h);
        }
        printf("\n");
        remove("crt_dir\\a.txt");
        remove("crt_dir\\b.txt");
        printf("rmdir non-empty %d\n", _rmdir("crt_dir"));
        remove("crt_dir\\c.bin");
        printf("rmdir %d\n", _rmdir("crt_dir"));
    }

    printf("env %s\n", getenv("XEL_TEST_VAR") ? getenv("XEL_TEST_VAR") : "(none)");
    _putenv_s("XEL_SET_HERE", "yes");
    printf("putenv %s\n", getenv("XEL_SET_HERE"));

    {
        unsigned code = 0;
        HANDLE t = (HANDLE)_beginthreadex(NULL, 0, worker, (void *)100, 0, NULL);
        WaitForSingleObject(t, INFINITE);
        GetExitCodeThread(t, (DWORD *)&code);
        CloseHandle(t);
        printf("thread %u\n", code);
    }

    {
        PTP_WORK work = CreateThreadpoolWork(work_cb, NULL, NULL);
        HANDLE ev = CreateEventW(NULL, FALSE, FALSE, NULL);
        PTP_TIMER timer = CreateThreadpoolTimer(timer_cb, ev, NULL);
        ULARGE_INTEGER due;
        FILETIME ft;
        for (int i = 0; i < 10; i++) SubmitThreadpoolWork(work);
        WaitForThreadpoolWorkCallbacks(work, FALSE);
        CloseThreadpoolWork(work);
        printf("pool %ld\n", pool_count);
        due.QuadPart = (ULONGLONG)-100000; /* 10 ms from now */
        ft.dwLowDateTime = due.LowPart;
        ft.dwHighDateTime = due.HighPart;
        SetThreadpoolTimer(timer, &ft, 0, 0);
        printf("timer %s\n", WaitForSingleObject(ev, 5000) == WAIT_OBJECT_0 ? "fired" : "late");
        WaitForThreadpoolTimerCallbacks(timer, TRUE);
        CloseThreadpoolTimer(timer);
        CloseHandle(ev);
    }
    return 3;
}

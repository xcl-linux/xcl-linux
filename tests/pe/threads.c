// Threads: TLS (static and TlsAlloc), events, waits, critical sections,
// SRW locks, condition variables, WaitOnAddress, thread exit codes.
#include <windows.h>
#include <stdio.h>
#pragma comment(lib, "synchronization.lib")

#define N 16
static __declspec(thread) int tls_counter = 100;
static DWORD tls_slot;
static CRITICAL_SECTION cs;
static SRWLOCK srw = SRWLOCK_INIT;
static CONDITION_VARIABLE cv = CONDITION_VARIABLE_INIT;
static long shared_cs = 0, shared_srw = 0, ready = 0;
static volatile LONG gate = 0;
static HANDLE start_event;

static DWORD WINAPI worker(LPVOID arg) {
    int id = (int)(INT_PTR)arg;
    WaitForSingleObject(start_event, INFINITE);
    for (int i = 0; i < 1000; i++) tls_counter++;
    TlsSetValue(tls_slot, (LPVOID)(INT_PTR)(id * 10));
    for (int i = 0; i < 10000; i++) {
        EnterCriticalSection(&cs);
        shared_cs++;
        LeaveCriticalSection(&cs);
        AcquireSRWLockExclusive(&srw);
        shared_srw++;
        ReleaseSRWLockExclusive(&srw);
    }
    AcquireSRWLockExclusive(&srw);
    ready++;
    WakeAllConditionVariable(&cv);
    ReleaseSRWLockExclusive(&srw);
    LONG zero = 0;
    while (gate == 0) WaitOnAddress(&gate, &zero, sizeof gate, INFINITE);
    int ok = tls_counter == 1100 && (INT_PTR)TlsGetValue(tls_slot) == id * 10;
    if (id == 3) ExitThread(300 + ok);
    return 200 + ok;
}

int main(void) {
    InitializeCriticalSection(&cs);
    tls_slot = TlsAlloc();
    start_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    HANDLE t[N];
    for (int i = 0; i < N; i++) t[i] = CreateThread(NULL, 0, worker, (LPVOID)(INT_PTR)i, 0, NULL);
    SetEvent(start_event);
    AcquireSRWLockExclusive(&srw);
    while (ready < N) SleepConditionVariableSRW(&cv, &srw, INFINITE, 0);
    ReleaseSRWLockExclusive(&srw);
    printf("all %d threads ready\n", N);
    InterlockedExchange(&gate, 1);
    WakeByAddressAll((PVOID)&gate);
    DWORD r = WaitForMultipleObjects(N, t, TRUE, 10000);
    printf("wait all: %lu\n", r);
    int good = 0;
    for (int i = 0; i < N; i++) {
        DWORD code = 0;
        GetExitCodeThread(t[i], &code);
        good += code == (i == 3 ? 301u : 201u);
        CloseHandle(t[i]);
    }
    printf("exit codes good: %d\n", good);
    printf("critical section count %ld, srw count %ld\n", shared_cs, shared_srw);
    printf("main tls %d\n", tls_counter);
    HANDLE e = CreateEventW(NULL, FALSE, FALSE, NULL);
    DWORD before = GetTickCount();
    r = WaitForSingleObject(e, 50);
    DWORD took = GetTickCount() - before;
    printf("timeout: %lu, took at least 40 ms: %d\n", r, took >= 40);
    return 0;
}

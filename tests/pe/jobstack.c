/* A job run on a stack of the program's own, as titles run their jobs: rsp
   switched to memory from VirtualAlloc (below the thread's stack here), the
   TEB left alone. The job's 64 KB of locals go through the CRT's __chkstk,
   which probes from the TEB's StackLimit down when its target is below it,
   and an exception raised in the job reaches the job's own handler. */
#include <malloc.h>
#include <stdio.h>
#include <windows.h>

static __declspec(noinline) int job(int n) {
    SIZE_T bytes = 64 * 1024;
    volatile char *big = _alloca(bytes);
    SecureZeroMemory((void *)big, bytes);
    big[0] = (char)n;
    big[bytes - 1] = (char)n;
    int caught = 0;
    __try {
        RaiseException(0xE0000042, 0, 0, NULL);
    } __except (GetExceptionCode() == 0xE0000042 ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        caught = 1;
    }
    return big[0] + big[bytes - 1] + caught;
}

/* Calls f(n) with rsp at `top` (16-aligned), and comes back. */
__attribute__((naked)) static int on_stack(void *top, int (*f)(int), int n) {
    __asm__ volatile(
        "push %rbp\n"
        "mov %rsp, %rbp\n"
        "mov %rcx, %rsp\n"
        "sub $32, %rsp\n"
        "mov %r8d, %ecx\n"
        "call *%rdx\n"
        "mov %rbp, %rsp\n"
        "pop %rbp\n"
        "ret\n");
}

/* On a thread of its own, as the title's workers are (its stack mapped
   with a guard page below it, the job's stack elsewhere). */
static DWORD WINAPI worker(void *result) {
    SIZE_T size = 1 << 20;
    char *stack = VirtualAlloc(NULL, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    *(int *)result = stack ? on_stack(stack + size, job, 20) : -1;
    return 0;
}

int main(void) {
    int r = 0;
    HANDLE t = CreateThread(NULL, 256 << 10, worker, &r, 0, NULL);
    if (!t) {
        printf("no thread\n");
        return 1;
    }
    WaitForSingleObject(t, INFINITE);
    printf("job on its own stack returned %d\n", r);
    return 0;
}

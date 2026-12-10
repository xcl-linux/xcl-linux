// Structured exceptions: faults and RaiseException caught by __except,
// __finally blocks run while unwinding, filters that continue execution.
#include <windows.h>
#include <stdio.h>

// clang (without /EHa) only protects calls inside __try: faults happen in
// functions of their own.
static int *volatile null_ptr = 0;
static int finally_ran = 0;
static volatile int zero = 0;
__declspec(noinline) static void write_null(void) { *null_ptr = 1; }
__declspec(noinline) static int divide(int x) { return x / zero; }

static int filter(DWORD code, DWORD want) {
    printf("filter sees %08lx\n", code);
    return code == want ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH;
}

__declspec(noinline) static void deep(int n) {
    __try {
        if (n == 0) RaiseException(0xE0001234, 0, 0, NULL);
        else deep(n - 1);
    } __finally {
        finally_ran++;
    }
}

static LONG CALLBACK veh(EXCEPTION_POINTERS *p) {
    if (p->ExceptionRecord->ExceptionCode == 0xE0000BAD) {
        printf("vectored handler\n");
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

int main(void) {
    __try {
        write_null();
    } __except (filter(GetExceptionCode(), EXCEPTION_ACCESS_VIOLATION)) {
        printf("caught access violation\n");
    }

    __try {
        printf("%d\n", divide(10));
    } __except (filter(GetExceptionCode(), EXCEPTION_INT_DIVIDE_BY_ZERO)) {
        printf("caught divide by zero\n");
    }

    __try {
        deep(5);
    } __except (filter(GetExceptionCode(), 0xE0001234)) {
        printf("caught raised exception, %d finally blocks ran\n", finally_ran);
    }

    __try {
        __try {
            RaiseException(0xE0000001, 0, 0, NULL);
        } __except (filter(GetExceptionCode(), 0xE0000002)) {
            printf("wrong handler\n");
        }
    } __except (filter(GetExceptionCode(), 0xE0000001)) {
        printf("outer handler caught it\n");
    }

    ULONG_PTR args[2] = {11, 22};
    __try {
        RaiseException(0xE0000003, 0, 2, args);
    } __except (GetExceptionInformation()->ExceptionRecord->NumberParameters == 2 &&
                GetExceptionInformation()->ExceptionRecord->ExceptionInformation[1] == 22
                    ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        printf("parameters arrived\n");
    }

    PVOID h = AddVectoredExceptionHandler(1, veh);
    RaiseException(0xE0000BAD, 0, 0, NULL);
    printf("continued after vectored handler\n");
    RemoveVectoredExceptionHandler(h);

    int n = 0;
    for (int i = 0; i < 1000; i++) {
        __try {
            RaiseException(0xE0000004, 0, 0, NULL);
        } __except (EXCEPTION_EXECUTE_HANDLER) {
            n++;
        }
    }
    printf("%d exceptions in a loop\n", n);
    return 0;
}

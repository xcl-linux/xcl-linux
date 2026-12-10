// An uncaught access violation: the process ends with the exception code
// and a report naming the module and offset.
#include <stdio.h>
static volatile int *bad = (int *)0x10;
__declspec(noinline) void crash_here(void) { *bad = 1; }
int main(void) {
    printf("about to crash\n");
    fflush(stdout);
    crash_here();
    printf("not reached\n");
    return 0;
}

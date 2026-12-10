// C++ exceptions through the MSVC runtime: throw across frames with
// destructors, catch by type and by base, rethrow, catch(...), nested try.
#include <stdio.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>

static int alive = 0;
struct Guard {
    const char *name;
    Guard(const char *n) : name(n) { alive++; }
    ~Guard() { alive--; printf("~%s\n", name); }
};

struct MyError : std::runtime_error {
    int code;
    MyError(const char *m, int c) : std::runtime_error(m), code(c) {}
};

__declspec(noinline) void level3(int x) {
    Guard g("level3");
    if (x == 1) throw MyError("my error", 42);
    if (x == 2) throw std::string("a string");
    if (x == 3) throw 7;
    if (x == 4) { std::vector<int> v; v.at(3); }
}
__declspec(noinline) void level2(int x) { Guard g("level2"); level3(x); }
__declspec(noinline) void level1(int x) {
    Guard g("level1");
    try {
        level2(x);
    } catch (int i) {
        printf("level1 caught int %d, rethrowing\n", i);
        throw;
    }
}

int main() {
    try { level1(1); } catch (const MyError &e) { printf("caught MyError '%s' code %d\n", e.what(), e.code); }
    try { level1(2); } catch (const std::string &s) { printf("caught string '%s'\n", s.c_str()); }
    try { level1(3); } catch (int i) { printf("caught rethrown int %d\n", i); }
    try { level1(4); } catch (const std::exception &e) { printf("caught std::exception (out_of_range)\n"); }
    try {
        try { throw std::runtime_error("inner"); }
        catch (const std::exception &e) { printf("inner catch '%s'\n", e.what()); throw std::logic_error("from catch"); }
    } catch (const std::logic_error &e) { printf("outer catch '%s'\n", e.what()); }
    try { auto p = std::make_unique<Guard>("heap"); throw 1.5; } catch (...) { printf("caught ...\n"); }
    int n = 0;
    for (int i = 0; i < 1000; i++) { try { throw i; } catch (int v) { n += v == i; } }
    printf("%d throws in a loop\n", n);
    printf("alive %d\n", alive);
    return alive;
}

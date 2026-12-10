// link: md
// C++ with the runtime DLLs a title ships (vcruntime140, msvcp140) on our
// ucrtbase: iostreams, strings, containers, exceptions across DLLs,
// threads, file streams, locale-free formatting.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct Tracked {
    static int alive;
    Tracked() { ++alive; }
    ~Tracked() { --alive; }
};
int Tracked::alive = 0;

static void thrower() {
    Tracked t;
    throw std::runtime_error("from msvcp");
}

int main() {
    std::cout << "hello " << 42 << ' ' << 2.5 << std::endl;
    std::string s = "abc";
    s += std::to_string(123);
    s.insert(0, ">");
    std::cout << s << " " << s.size() << " " << s.find("12") << std::endl;

    std::vector<int> v;
    for (int i = 0; i < 1000; i++) v.push_back(i * i);
    std::map<std::string, int> m{{"b", 2}, {"a", 1}, {"c", 3}};
    std::cout << v[999] << " " << m.begin()->first << m.rbegin()->second << std::endl;

    try {
        thrower();
    } catch (const std::exception &e) {
        std::cout << "caught " << e.what() << " alive " << Tracked::alive << std::endl;
    }
    try {
        v.at(5000);
    } catch (const std::out_of_range &) {
        std::cout << "out_of_range" << std::endl;
    }

    std::mutex mu;
    long total = 0;
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; t++)
        ts.emplace_back([&, t] {
            for (int i = 0; i < 10000; i++) {
                std::lock_guard<std::mutex> g(mu);
                total += t;
            }
        });
    for (auto &t : ts) t.join();
    std::cout << "threads " << total << std::endl;

    {
        std::ofstream out("cxxmd.txt");
        out << "first line\n" << 7 << " " << 1.25 << "\n";
    }
    {
        std::ifstream in("cxxmd.txt");
        std::string line;
        int n;
        double d;
        std::getline(in, line);
        in >> n >> d;
        std::cout << "file [" << line << "] " << n << " " << d << std::endl;
    }
    std::remove("cxxmd.txt");

    std::ostringstream os;
    os.precision(3);
    os << std::fixed << 3.14159 << "|" << std::hex << 255 << "|" << std::scientific << 1234.5;
    std::cout << os.str() << std::endl;
    std::istringstream is("10 20 thirty");
    int a, b;
    std::string c;
    is >> a >> b >> c;
    std::cout << a + b << " " << c << std::endl;

    auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "slept " << (ms >= 20 && ms < 1000 ? "ok" : "wrong") << std::endl;

    auto p = std::make_shared<Tracked>();
    std::weak_ptr<Tracked> w = p;
    p.reset();
    std::cout << "expired " << w.expired() << " alive " << Tracked::alive << std::endl;
    return 0;
}

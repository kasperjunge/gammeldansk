// Build posting blocks for retained reference rows (A lines on stdin).
#include "grams.hpp"

namespace postings {
constexpr U32 limit = 1u << 16;
struct Meta { U32 size, letters; };

template<class T> void write(const T *p, size_t n) {
    if (std::fwrite(p, sizeof(T), n, stdout) != n) throw std::runtime_error("Index write failed");
}

// High 16 bits of the gram identify its bucket. The other 48 and the
// within-block passage number fit in one word. No gram bits are discarded.
void build() {
    std::string line;
    std::vector<U64> hashes, items;
    std::vector<Meta> rows;
    std::vector<std::vector<U64>> buckets(limit);
    while (true) {
        rows.clear();
        while (rows.size() < limit && std::getline(std::cin, line)) {
            if (line.empty() || line[0] != 'A') throw std::runtime_error("Expected retained reference");
            auto letters = extract(line, hashes);
            if (hashes.empty() || hashes.size() > 10000) throw std::runtime_error("Invalid gram count");
            for (auto h : hashes) buckets[h >> 48].push_back((h << 16) | rows.size());
            rows.push_back({U32(hashes.size()), letters});
        }
        if (rows.empty()) break;
        U32 n = rows.size();
        write(&n, 1);
        write(rows.data(), n);
        std::vector<U32> ends;
        items.clear();
        for (auto &bucket : buckets) {
            std::sort(bucket.begin(), bucket.end());
            items.insert(items.end(), bucket.begin(), bucket.end());
            ends.push_back(items.size());
            bucket.clear();
        }
        write(ends.data(), ends.size());
        write(items.data(), items.size());
    }
    if (!std::cin.eof() || std::fflush(stdout)) throw std::runtime_error("Failed index stream");
}
}

#ifndef INDEX_LIBRARY
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    postings::build();
}
#endif

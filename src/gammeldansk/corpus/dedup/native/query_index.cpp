// Merge sorted candidate grams with one immutable posting block at a time.
#define INDEX_LIBRARY
#include "posting_index.cpp"
#include <fstream>

namespace postings {
struct Probe {
    U32 size;
    bool held;
    Decision decision;
};
struct Range { U32 start, end; };
using Key = std::pair<U64, U32>;

bool qualifies(U32 n, U32 m, U32 common) {
    return 5 * common >= 4 * (n + m - common)
        || (common >= 16 && 2 * common >= std::min(n, m));
}

template<class T> void read(std::ifstream &in, T *p, size_t count) {
    if (!in.read(reinterpret_cast<char *>(p), count * sizeof(T)))
        throw std::runtime_error("Incomplete posting block");
}

void reference(std::ifstream &in, const std::vector<Key> &keys,
               std::vector<Probe> &probes, U32 &base) {
    U32 n;
    read(in, &n, 1);
    if (!n || n > limit || n > UINT32_MAX - base) throw std::runtime_error("Invalid block length");
    std::vector<Meta> rows(n);
    std::vector<U32> ends(limit);
    read(in, rows.data(), n);
    read(in, ends.data(), limit);
    U32 total = 0;
    for (auto r : rows) {
        if (!r.size || r.size > 10000) throw std::runtime_error("Invalid gram count");
        total += r.size;
        Decision d{0, 0, 0, r.letters};
        write(&d, 1);
    }
    if (!std::is_sorted(ends.begin(), ends.end()) || total != ends.back())
        throw std::runtime_error("Invalid posting offsets");
    std::vector<U64> data(total);
    read(in, data.data(), total);
    // Keep references to runs, not a Cartesian product for common phrases.
    std::vector<std::vector<Range>> runs(probes.size());
    U32 pos = 0;
    for (auto [hash, id] : keys) {
        if (probes[id].decision.previous) continue;
        U32 bucket = hash >> 48;
        U32 start = bucket ? ends[bucket - 1] : 0;
        U64 key = hash << 16;
        pos = std::max(pos, start);
        while (pos < ends[bucket] && data[pos] < key) ++pos;
        U32 end = pos;
        while (end < ends[bucket] && (data[end] >> 16) == (key >> 16)) ++end;
        if (end > pos) runs[id].push_back({pos, end});
    }
    std::vector<U32> counts(n), touched;
    for (size_t i = 0; i < probes.size(); ++i) {
        auto &q = probes[i];
        for (auto run : runs[i]) {
            for (U32 j = run.start; j < run.end; ++j) {
                U32 r = data[j] & 65535u;
                if (r >= n) throw std::runtime_error("Invalid row index");
                if (!counts[r]++) touched.push_back(r);
            }
        }
        for (U32 r : touched) {
            U32 common = counts[r], id = base + r + 1;
            counts[r] = 0;
            auto &out = q.decision;
            if ((!out.previous || id < out.previous) && qualifies(q.size, rows[r].size, common))
                out = {id, common, q.size + rows[r].size - common, out.letters};
        }
        touched.clear();
    }
    base += n;
}

// Compare candidates in input order. Only earlier survivors may suppress a row.
void candidates(const std::vector<Key> &keys, std::vector<Probe> &probes, U32 base) {
    if (probes.size() > UINT32_MAX - base) throw std::runtime_error("Too many passages");
    std::vector<std::vector<Range>> runs(probes.size());
    if (keys.size() >= UINT32_MAX) throw std::runtime_error("Too many candidate grams");
    for (U32 start = 0, end; start < keys.size(); start = end) {
        end = start + 1;
        while (end < keys.size() && keys[start].first == keys[end].first) ++end;
        for (U32 i = start + 1; i < end; ++i)
            runs[keys[i].second].push_back({start, i});
    }
    std::vector<U32> counts(probes.size()), touched;
    for (U32 i = 0; i < probes.size(); ++i) {
        auto &q = probes[i];
        auto &out = q.decision;
        if (!out.previous && !q.held) {
            for (auto run : runs[i]) {
                for (U32 j = run.start; j < run.end; ++j) {
                    U32 r = keys[j].second;
                    if (!probes[r].decision.previous && !counts[r]++) touched.push_back(r);
                }
            }
            for (U32 r : touched) {
                U32 common = counts[r], id = base + r + 1;
                counts[r] = 0;
                if ((!out.previous || id < out.previous) && qualifies(q.size, probes[r].size, common))
                    out = {id, common, q.size + probes[r].size - common, out.letters};
            }
            touched.clear();
        }
        write(&out, 1);
    }
}
}

int main(int argc, char **argv) {
    using namespace postings;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string line;
    std::vector<U64> grams;
    std::vector<Key> keys;
    std::vector<Probe> probes;
    while (std::getline(std::cin, line)) {
        if (line.empty() || (line[0] != 'N' && line[0] != 'X'))
            throw std::runtime_error("Expected candidate or exclusion");
        U32 letters = extract(line, grams);
        if (grams.empty() || grams.size() > 10000) throw std::runtime_error("Invalid gram count");
        if (line[0] == 'N')
            for (auto h : grams) keys.emplace_back(h, probes.size());
        probes.push_back({U32(grams.size()), line[0] == 'X', {0, 0, 0, letters}});
    }
    if (!std::cin.eof()) throw std::runtime_error("Candidate read failed");
    std::sort(keys.begin(), keys.end());
    U32 base = 0;
    for (int i = 1; i < argc; ++i) {
        std::ifstream input(argv[i], std::ios::binary);
        if (!input || input.peek() == EOF) throw std::runtime_error("Missing or empty index");
        while (input.peek() != EOF) reference(input, keys, probes, base);
        if (input.bad()) throw std::runtime_error("Posting read failed");
    }
    candidates(keys, probes, base);
    return std::fflush(stdout) ? 1 : 0;
}

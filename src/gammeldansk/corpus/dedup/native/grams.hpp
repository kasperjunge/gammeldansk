// Gram extraction for the near-copy rule. Ported from homerepo
// releases/v0.11/code/v011_overlap.cpp. grams.py is the Python reference.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using U64 = uint64_t;
using U32 = uint32_t;

U64 mix(U64 value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

// Input is UTF-8, already case-folded and with a single space between fields.
// Split on everything except ASCII digits and Latin letters through U+017F.
U32 extract(const std::string &line, std::vector<U64> &grams) {
    U64 window[5] = {}, token = 0;
    U32 tokens = 0, letters = 0;
    bool alphabetic = false;
    grams.clear();
    for (size_t i = 1; i <= line.size(); ++i) {
        U32 c = i == line.size() ? 32 : (uint8_t)line[i];
        if (c >= 192 && c < 224 && i + 1 < line.size()) {
            c = ((c & 31) << 6) | (line[++i] & 63);
        } else if (c >= 128) {
            c = 0;
        }
        bool letter = (c >= 'a' && c <= 'z') || (c >= 192 && c <= 383 && c != 215 && c != 247);
        if (letter || (c >= '0' && c <= '9')) {
            alphabetic |= letter;
            token = token * 1000003 + c;
            continue;
        }
        if (c == 32) {
            letters += alphabetic;
            alphabetic = false;
        }
        if (token) {
            window[tokens++ % 5] = mix(token);
            token = 0;
            if (tokens >= 5) {
                U64 h = 0;
                for (U32 j = tokens - 5; j < tokens; ++j)
                    h = h * 0x9e3779b97f4a7c15ULL + window[j % 5];
                grams.push_back(mix(h));
            }
        }
    }
    std::sort(grams.begin(), grams.end());
    grams.erase(std::unique(grams.begin(), grams.end()), grams.end());
    return letters;
}

struct Row { U64 offset; U32 size, letters; char mode; };
struct Link { U32 row, next, tag; };
struct Decision { U32 previous, shared, total, letters; };

#include "../include/agitb.h"

#include <array>
#include <bitset>
#include <cstdint>

// A context-memory learner.
//
//  - long-term memory: a fixed hash table of contexts (the last 1..K inputs) and the input that followed them;
//    a longer context is stored only when the shorter ones predicted wrongly; nothing is ever evicted, so
//    hash collisions eventually leave no room for new contexts (#6a)
//  - working memory: the last two order-1 transitions, always overwritten, so that a length-2 cycle can always
//    be learned (#6b)
//  - inexact recall: a stored context one bit away from the current one predicts when no context matches (#10)
//  - followers: for each channel, the channels that followed it more than 60% of the time; they predict novel
//    inputs channel by channel (#11)
//  - history hash: a bijective hash of the whole input history; it decides a sparse guess when nothing else
//    predicts, so that every input leaves a permanent trace (#3)
//  - prediction is masked by the current input (#5); every step does the same fixed amount of work (#12)
class Memory
{
    static constexpr std::size_t L = 10, K = 7, H = 256;
    using B = std::bitset<L>;

    struct Entry {
        bool used = false;
        std::uint8_t k = 0;
        std::array<B, K> ctx{};                 // ctx[K-k..K-1], newest last
        B next{};
        bool operator==(const Entry&) const = default;
    };
    struct Link {
        bool used = false;
        B from{}, to{};
        bool operator==(const Link&) const = default;
    };

    std::array<Entry, H> ltm{};
    std::array<Link, 2> wm{};                   // wm[0] most recent
    std::array<std::array<std::uint16_t, L>, L> follow_count{};  // how often channel j followed channel i
    std::array<std::uint16_t, L> count{};                         // how often channel i was active
    std::array<B, K> window{};                  // window[K-1] is the current input
    std::uint64_t history = 0x9E3779B97F4A7C15ull;
    B prediction{};

    static std::uint64_t mix(std::uint64_t x) {
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27; x *= 0x94D049BB133111EBull;
        x ^= x >> 31;
        return x;
    }
    std::size_t slot(std::size_t k) const {
        std::uint64_t h = mix(k);
        for (std::size_t t = K - k; t < K; ++t)
            h = mix(h ^ window[t].to_ullong());
        return h % H;
    }
    bool matches(const Entry& e, std::size_t k) const {
        if (not e.used or e.k != k) return false;
        for (std::size_t t = K - k; t < K; ++t)
            if (e.ctx[t] != window[t]) return false;
        return true;
    }
    // the longest stored context that matches the window exactly (0 if none)
    std::size_t longest_match() const {
        for (std::size_t k = K; k >= 1; --k)
            if (matches(ltm[slot(k)], k)) return k;
        return 0;
    }

    void learn(const B& p) {
        // long-term memory: every matching context now points to p; on a wrong prediction, one longer context is stored
        const std::size_t k_match = longest_match();
        for (std::size_t k = 1; k <= k_match; ++k) {
            Entry& e = ltm[slot(k)];
            if (matches(e, k)) e.next = p;
        }
        if (prediction != p and k_match < K) {
            const std::size_t k = k_match + 1;
            Entry& e = ltm[slot(k)];
            if (not e.used) {
                e.used = true; e.k = std::uint8_t(k); e.ctx = {};
                for (std::size_t t = K - k; t < K; ++t) e.ctx[t] = window[t];
                e.next = p;
            }
        }

        // working memory
        const B prev = window[K - 1];
        if (wm[0].used and wm[0].from == prev) wm[0].to = p;
        else if (wm[1].used and wm[1].from == prev) { wm[1].to = p; std::swap(wm[0], wm[1]); }
        else { wm[1] = wm[0]; wm[0] = Link{ true, prev, p }; }

        // followers
        for (std::size_t i = 0; i < L; ++i)
            if (prev[i]) {
            {
                if (count[i] == 0xFFFF) { count[i] /= 2; for (auto& c : follow_count[i]) c /= 2; }
                ++count[i];
                for (std::size_t j = 0; j < L; ++j) follow_count[i][j] += p[j];
            }
            }
    }

    B predict() const {
        const B p = window[K - 1];

        if (const std::size_t k = longest_match(); k > 0)
            return ltm[slot(k)].next;

        for (const Link& l : wm)
            if (l.used and l.from == p) return l.to;

        // inexact recall: the longest stored context one bit away (every entry is examined, used or not)
        int best = -1; std::size_t best_k = 0;
        for (std::size_t i = 0; i < H; ++i) {
            const Entry& e = ltm[i];
            std::size_t d = 0;
            for (std::size_t t = K - e.k; t < K; ++t) d += (e.ctx[t] ^ window[t]).count();
            if (e.used and e.k > 0 and d == 1 and e.k > best_k) { best = int(i); best_k = e.k; }
        }
        if (best >= 0) return ltm[best].next;

        B f;
        for (std::size_t i = 0; i < L; ++i)
            if (p[i])
                for (std::size_t j = 0; j < L; ++j)
                    if (5 * follow_count[i][j] > 3 * count[i]) f[j] = true;    // followed more than 60% of the time
        if (f.any()) return f;

        const std::uint64_t g = mix(history ^ p.to_ullong());
        return B(g & (g >> 10) & (g >> 20));    // a sparse guess decided by the whole history
    }

public:
    bool operator==(const Memory&) const = default;

    B operator()(const B& p) {
        learn(p);
        history = mix(history ^ p.to_ullong());         // bijective: different histories never meet
        for (std::size_t t = 0; t + 1 < K; ++t) window[t] = window[t + 1];
        window[K - 1] = p;
        prediction = predict() & ~p;
        return prediction;
    }
};

// Usage: memory <repetitions> <seed> [test]   (seeds the run; with a test number, runs only that test)
int main(int argc, char* argv[])
{
    using AGITB = sprogar::AGI::TestBed<Memory>;

    const size_t repetitions = argc > 1 ? std::stoul(argv[1]) : 10;
    if (argc > 3)
        return !AGITB::run((unsigned)std::stoul(argv[3]), (unsigned)std::stoul(argv[2]));
    if (argc > 2)
        sprogar::AGI::utils::rng.seed(std::stoul(argv[2]));
    AGITB::run(repetitions);
    return 0;
}

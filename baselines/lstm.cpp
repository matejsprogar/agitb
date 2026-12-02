#include "../include/agitb.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <deque>
#include <vector>

// Baseline learner: an LSTM trained online by truncated backpropagation through time.
//
//  - input: the current input (L bits); output: L sigmoid units, one per channel, thresholded at 1/2
//  - hidden: one LSTM layer of H cells
//  - learning: on every step, one gradient step (cross-entropy) that makes the last T inputs predict the input
//    that followed them; the gradient flows back through the T steps of the window (truncated BPTT)
//  - prediction: the network's output after the window, masked by the current input (#5)
//  - initial weights come from a fixed generator, so every instance starts the same (#1); fixed work per step (#12)
class MyAGI
{
    static constexpr std::size_t L = 10, H = 32, T = 8, G = 4 * H;    // gates: i, f, g, o
    static constexpr float rate = 0.1f;

    using Vec = std::vector<float>;

    Vec Wx = Vec(G * L), Wh = Vec(G * H), b = Vec(G);                // gate weights
    Vec Wy = Vec(L * H), by = Vec(L);                                // output weights
    Vec h0 = Vec(H), c0 = Vec(H);                                    // state at the start of the window
    std::deque<std::bitset<L>> window;                               // the last (up to) T inputs
    Vec y = Vec(L, 0.0f);                                            // output after the window

    struct Step { std::bitset<L> x; Vec h_prev, c_prev, i, f, g, o, c, h; };

    static float sigmoid(float a) { return 1.0f / (1.0f + std::exp(-a)); }

    Step step(const std::bitset<L>& x, const Vec& h_prev, const Vec& c_prev) const
    {
        Step s{ x, h_prev, c_prev, Vec(H), Vec(H), Vec(H), Vec(H), Vec(H), Vec(H) };
        for (std::size_t j = 0; j < H; ++j) {
            float a[4];
            for (std::size_t q = 0; q < 4; ++q) {
                const std::size_t r = q * H + j;
                float sum = b[r];
                for (std::size_t k = 0; k < L; ++k)
                    if (x[k]) sum += Wx[r * L + k];
                for (std::size_t k = 0; k < H; ++k)
                    sum += Wh[r * H + k] * h_prev[k];
                a[q] = sum;
            }
            s.i[j] = sigmoid(a[0]);
            s.f[j] = sigmoid(a[1]);
            s.g[j] = std::tanh(a[2]);
            s.o[j] = sigmoid(a[3]);
            s.c[j] = s.f[j] * c_prev[j] + s.i[j] * s.g[j];
            s.h[j] = s.o[j] * std::tanh(s.c[j]);
        }
        return s;
    }

    Vec output(const Vec& h) const
    {
        Vec out(L);
        for (std::size_t o = 0; o < L; ++o) {
            float sum = by[o];
            for (std::size_t k = 0; k < H; ++k)
                sum += Wy[o * H + k] * h[k];
            out[o] = sigmoid(sum);
        }
        return out;
    }

    std::vector<Step> unroll() const
    {
        std::vector<Step> steps;
        Vec h = h0, c = c0;
        for (const auto& x : window) {
            steps.push_back(step(x, h, c));
            h = steps.back().h;
            c = steps.back().c;
        }
        return steps;
    }

    // one gradient step: the window should have predicted p
    void learn(const std::bitset<L>& p)
    {
        const std::vector<Step> steps = unroll();
        if (steps.empty())
            return;
        const Vec out = output(steps.back().h);

        Vec dh(H, 0.0f), dc(H, 0.0f);
        for (std::size_t o = 0; o < L; ++o) {
            const float d = out[o] - float(p[o]);
            for (std::size_t k = 0; k < H; ++k) {
                dh[k] += d * Wy[o * H + k];
                Wy[o * H + k] -= rate * d * steps.back().h[k];
            }
            by[o] -= rate * d;
        }

        Vec dWx(G * L, 0.0f), dWh(G * H, 0.0f), db(G, 0.0f);
        for (std::size_t t = steps.size(); t-- > 0;) {
            const Step& s = steps[t];
            Vec dh_prev(H, 0.0f), dc_prev(H, 0.0f);
            for (std::size_t j = 0; j < H; ++j) {
                const float tc = std::tanh(s.c[j]);
                const float dcj = dc[j] + dh[j] * s.o[j] * (1 - tc * tc);
                const float da[4] = {
                    dcj * s.g[j] * s.i[j] * (1 - s.i[j]),
                    dcj * s.c_prev[j] * s.f[j] * (1 - s.f[j]),
                    dcj * s.i[j] * (1 - s.g[j] * s.g[j]),
                    dh[j] * tc * s.o[j] * (1 - s.o[j]) };
                dc_prev[j] = dcj * s.f[j];
                for (std::size_t q = 0; q < 4; ++q) {
                    const std::size_t r = q * H + j;
                    db[r] += da[q];
                    for (std::size_t k = 0; k < L; ++k)
                        if (s.x[k]) dWx[r * L + k] += da[q];
                    for (std::size_t k = 0; k < H; ++k) {
                        dWh[r * H + k] += da[q] * s.h_prev[k];
                        dh_prev[k] += da[q] * Wh[r * H + k];
                    }
                }
            }
            dh.swap(dh_prev);
            dc.swap(dc_prev);
        }
        for (std::size_t r = 0; r < G * L; ++r) Wx[r] -= rate * std::clamp(dWx[r], -1.0f, 1.0f);
        for (std::size_t r = 0; r < G * H; ++r) Wh[r] -= rate * std::clamp(dWh[r], -1.0f, 1.0f);
        for (std::size_t r = 0; r < G; ++r) b[r] -= rate * std::clamp(db[r], -1.0f, 1.0f);
    }

public:
    MyAGI()
    {
        for (std::size_t r = 0; r < Wx.size(); ++r) Wx[r] = 0.1f * std::sin(float(r));
        for (std::size_t r = 0; r < Wh.size(); ++r) Wh[r] = 0.1f * std::cos(float(r));
        for (std::size_t r = 0; r < Wy.size(); ++r) Wy[r] = 0.1f * std::sin(float(r) + 0.5f);
        for (std::size_t j = 0; j < H; ++j) b[H + j] = 1.0f;          // forget-gate bias
        y = output(h0);
    }

    bool operator==(const MyAGI&) const = default;

    std::bitset<L> operator()(const std::bitset<L>& p)
    {
        learn(p);

        // slide the window: the oldest input moves into the start state
        window.push_back(p);
        if (window.size() > T) {
            const Step s = step(window.front(), h0, c0);
            h0 = s.h;
            c0 = s.c;
            window.pop_front();
        }

        // predict the next input, never repeating a bit that is on now
        const std::vector<Step> steps = unroll();
        y = output(steps.back().h);
        std::bitset<L> prediction;
        for (std::size_t o = 0; o < L; ++o)
            prediction[o] = y[o] > 0.5f && !p[o];
        return prediction;
    }
};

// Usage: lstm <repetitions> <seed> [test]   (seeds the run; with a test number, runs only that test)
int main(int argc, char* argv[])
{
    using AGITB = sprogar::AGI::TestBed<MyAGI>;

    const size_t repetitions = argc > 1 ? std::stoul(argv[1]) : 10;
    if (argc > 3)
        return !AGITB::run((unsigned)std::stoul(argv[3]), (unsigned)std::stoul(argv[2]));
    if (argc > 2)
        sprogar::AGI::utils::rng.seed(std::stoul(argv[2]));
    AGITB::run(repetitions);
    return 0;
}

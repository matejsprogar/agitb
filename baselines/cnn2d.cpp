#include "../include/agitb.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>

// Baseline learner: a convolutional network over time and channels, trained online.
//
//  - input: the last T inputs, as a T x L grid (time x channel); missing steps are silent
//  - layer 1: F maps, kernels 3 x 3 (causal in time, centred over channels, zero padding), tanh
//  - layer 2: F maps at the newest step, kernels 3 x 3 over layer 1 (time dilation 2, centred over channels), tanh;
//    receptive field 7 steps back in time
//  - output: one convolution over channels (width 3) of layer 2, one shared bias, sigmoid, thresholded at 1/2
//  - all weights are shared across time and across channel positions; nothing is position-specific
//  - learning: on every step, one gradient step (cross-entropy) from the previous window towards the input that followed it
//  - prediction: the network's output for the current window, masked by the current input (#5)
//  - initial weights come from a fixed generator, so every instance starts the same (#1)
class CNN2D
{
    static constexpr int L = 10, T = 8, F = 8, W = 3, DIL = 2;
    static constexpr float rate = 0.1f;

    using Grid = std::array<std::array<float, L>, T>;

    std::array<std::array<std::array<float, W>, W>, F> w1{};                    // w1[f][d][c]: d steps back, channel offset c-1
    std::array<float, F> b1{};
    std::array<std::array<std::array<std::array<float, W>, F>, W>, F> w2{};     // w2[f][d][g][c]: map g, DIL*d steps back
    std::array<float, F> b2{};
    std::array<std::array<float, W>, F> wy{};                                   // wy[f][c]: map f, channel offset c-1
    float by = 0;

    std::array<std::bitset<L>, T> x{};                                          // x[T-1] is the current input
    std::array<Grid, F> h1{};
    std::array<std::array<float, L>, F> h2{};
    std::array<float, L> y{};

    void forward()
    {
        for (int f = 0; f < F; ++f)
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < L; ++i) {
                    float s = b1[f];
                    for (int d = 0; d < W; ++d)
                        if (t - d >= 0)
                            for (int c = 0; c < W; ++c) {
                                const int j = i + c - 1;
                                if (j >= 0 && j < L && x[t - d][j]) s += w1[f][d][c];
                            }
                    h1[f][t][i] = std::tanh(s);
                }
        for (int f = 0; f < F; ++f)
            for (int i = 0; i < L; ++i) {
                float s = b2[f];
                for (int d = 0; d < W; ++d)
                    for (int g = 0; g < F; ++g)
                        for (int c = 0; c < W; ++c) {
                            const int j = i + c - 1;
                            if (j >= 0 && j < L) s += w2[f][d][g][c] * h1[g][T - 1 - DIL * d][j];
                        }
                h2[f][i] = std::tanh(s);
            }
        for (int i = 0; i < L; ++i) {
            float s = by;
            for (int f = 0; f < F; ++f)
                for (int c = 0; c < W; ++c) {
                    const int j = i + c - 1;
                    if (j >= 0 && j < L) s += wy[f][c] * h2[f][j];
                }
            y[i] = 1.0f / (1.0f + std::exp(-s));
        }
    }

    // one gradient step: the current window should have predicted p
    void learn(const std::bitset<L>& p)
    {
        auto step = [](float& w, float g) { w -= rate * std::clamp(g, -1.0f, 1.0f); };

        std::array<float, L> dy;
        for (int i = 0; i < L; ++i)
            dy[i] = y[i] - float(p[i]);

        // output layer
        std::array<std::array<float, L>, F> dh2{};
        std::array<std::array<float, W>, F> gwy{};
        float gby = 0;
        for (int i = 0; i < L; ++i) {
            gby += dy[i];
            for (int f = 0; f < F; ++f)
                for (int c = 0; c < W; ++c) {
                    const int j = i + c - 1;
                    if (j < 0 || j >= L) continue;
                    gwy[f][c] += dy[i] * h2[f][j];
                    dh2[f][j] += dy[i] * wy[f][c];
                }
        }

        // layer 2
        std::array<Grid, F> dh1{};
        std::array<std::array<std::array<std::array<float, W>, F>, W>, F> gw2{};
        std::array<float, F> gb2{};
        for (int f = 0; f < F; ++f)
            for (int i = 0; i < L; ++i) {
                const float da = dh2[f][i] * (1 - h2[f][i] * h2[f][i]);
                gb2[f] += da;
                for (int d = 0; d < W; ++d)
                    for (int g = 0; g < F; ++g)
                        for (int c = 0; c < W; ++c) {
                            const int j = i + c - 1;
                            if (j < 0 || j >= L) continue;
                            gw2[f][d][g][c] += da * h1[g][T - 1 - DIL * d][j];
                            dh1[g][T - 1 - DIL * d][j] += da * w2[f][d][g][c];
                        }
            }

        // layer 1
        std::array<std::array<std::array<float, W>, W>, F> gw1{};
        std::array<float, F> gb1{};
        for (int f = 0; f < F; ++f)
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < L; ++i) {
                    if (dh1[f][t][i] == 0) continue;
                    const float da = dh1[f][t][i] * (1 - h1[f][t][i] * h1[f][t][i]);
                    gb1[f] += da;
                    for (int d = 0; d < W; ++d)
                        if (t - d >= 0)
                            for (int c = 0; c < W; ++c) {
                                const int j = i + c - 1;
                                if (j >= 0 && j < L && x[t - d][j]) gw1[f][d][c] += da;
                            }
                }

        for (int f = 0; f < F; ++f) {
            for (int c = 0; c < W; ++c) step(wy[f][c], gwy[f][c]);
            for (int d = 0; d < W; ++d) for (int g = 0; g < F; ++g) for (int c = 0; c < W; ++c) step(w2[f][d][g][c], gw2[f][d][g][c]);
            for (int d = 0; d < W; ++d) for (int c = 0; c < W; ++c) step(w1[f][d][c], gw1[f][d][c]);
            step(b2[f], gb2[f]);
            step(b1[f], gb1[f]);
        }
        step(by, gby);
    }

public:
    CNN2D()
    {
        int n = 0;
        for (auto& a : w1) for (auto& b : a) for (auto& w : b) w = std::sin(float(++n) * 1.7f) / std::sqrt(float(W * W));
        for (auto& a : w2) for (auto& b : a) for (auto& c : b) for (auto& w : c) w = std::sin(float(++n) * 1.7f) / std::sqrt(float(W * F * W));
        for (auto& a : wy) for (auto& w : a) w = std::sin(float(++n) * 1.7f) / std::sqrt(float(F * W));
        forward();
    }

    bool operator==(const CNN2D&) const = default;

    std::bitset<L> operator()(const std::bitset<L>& p)
    {
        learn(p);

        for (int t = 0; t < T - 1; ++t)
            x[t] = x[t + 1];
        x[T - 1] = p;
        forward();

        // predict the next input, never repeating a bit that is on now
        std::bitset<L> prediction;
        for (int i = 0; i < L; ++i)
            prediction[i] = y[i] > 0.5f && !p[i];
        return prediction;
    }
};

// Usage: cnn2d <repetitions> <seed> [test]   (seeds the run; with a test number, runs only that test)
int main(int argc, char* argv[])
{
    using AGITB = sprogar::AGI::TestBed<CNN2D>;

    const size_t repetitions = argc > 1 ? std::stoul(argv[1]) : 10;
    if (argc > 3)
        return !AGITB::run((unsigned)std::stoul(argv[3]), (unsigned)std::stoul(argv[2]));
    if (argc > 2)
        sprogar::AGI::utils::rng.seed(std::stoul(argv[2]));
    AGITB::run(repetitions);
    return 0;
}

#include "../include/agitb.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>

// Baseline learner: a temporal convolutional network (TCN) trained online.
//
//  - input: the last T inputs, as a sequence of T time steps with L channels each (missing steps are silent)
//  - layer 1: F causal convolutions over time (kernel width 3, dilation 1), each weighting every input channel
//    separately, tanh
//  - layer 2: F causal convolutions over time (kernel width 3, dilation 2) of layer 1, tanh; receptive field 7 steps
//  - output: a dense layer from layer 2 at the newest step, L sigmoid units, thresholded at 1/2
//  - weights are shared across time, not across channels
//  - learning: on every step, one gradient step (cross-entropy) from the previous window towards the input that followed it
//  - prediction: the network's output for the current window, masked by the current input (#5)
//  - initial weights come from a fixed generator, so every instance starts the same (#1)
class TCN
{
    static constexpr int L = 10, T = 8, F = 16, W = 3, DIL = 2;
    static constexpr float rate = 0.1f;

    std::array<std::array<std::array<float, L>, W>, F> w1{};       // w1[f][d][j]: channel j, d steps back -> map f
    std::array<float, F> b1{};
    std::array<std::array<std::array<float, F>, W>, F> w2{};       // w2[f][d][g]: layer-1 map g, DIL*d steps back -> map f
    std::array<float, F> b2{};
    std::array<std::array<float, F>, L> wy{};                      // wy[i][f]: layer-2 map f -> output i
    std::array<float, L> by{};

    std::array<std::bitset<L>, T> x{};                             // x[T-1] is the current input
    std::array<std::array<float, T>, F> h1{};                      // layer 1, per map and time step
    std::array<float, F> h2{};                                     // layer 2 at the newest step
    std::array<float, L> y{};                                      // output for the current window

    void forward()
    {
        for (int f = 0; f < F; ++f)
            for (int t = 0; t < T; ++t) {
                float s = b1[f];
                for (int d = 0; d < W; ++d)
                    if (t - d >= 0)
                        for (int j = 0; j < L; ++j)
                            if (x[t - d][j]) s += w1[f][d][j];
                h1[f][t] = std::tanh(s);
            }
        for (int f = 0; f < F; ++f) {
            float s = b2[f];
            for (int d = 0; d < W; ++d)
                for (int g = 0; g < F; ++g)
                    s += w2[f][d][g] * h1[g][T - 1 - DIL * d];
            h2[f] = std::tanh(s);
        }
        for (int i = 0; i < L; ++i) {
            float s = by[i];
            for (int f = 0; f < F; ++f)
                s += wy[i][f] * h2[f];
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

        std::array<float, F> da2{};
        for (int f = 0; f < F; ++f) {
            float dh = 0;
            for (int i = 0; i < L; ++i)
                dh += dy[i] * wy[i][f];
            da2[f] = dh * (1 - h2[f] * h2[f]);
        }
        std::array<std::array<float, T>, F> dh1{};
        for (int f = 0; f < F; ++f)
            for (int d = 0; d < W; ++d)
                for (int g = 0; g < F; ++g)
                    dh1[g][T - 1 - DIL * d] += da2[f] * w2[f][d][g];

        for (int i = 0; i < L; ++i) {
            for (int f = 0; f < F; ++f)
                step(wy[i][f], dy[i] * h2[f]);
            step(by[i], dy[i]);
        }
        for (int f = 0; f < F; ++f) {
            for (int d = 0; d < W; ++d)
                for (int g = 0; g < F; ++g)
                    step(w2[f][d][g], da2[f] * h1[g][T - 1 - DIL * d]);
            step(b2[f], da2[f]);
        }
        for (int f = 0; f < F; ++f) {
            std::array<std::array<float, L>, W> gw{};
            float gb = 0;
            for (int t = 0; t < T; ++t) {
                const float da = dh1[f][t] * (1 - h1[f][t] * h1[f][t]);
                gb += da;
                for (int d = 0; d < W; ++d)
                    if (t - d >= 0)
                        for (int j = 0; j < L; ++j)
                            if (x[t - d][j]) gw[d][j] += da;
            }
            for (int d = 0; d < W; ++d)
                for (int j = 0; j < L; ++j)
                    step(w1[f][d][j], gw[d][j]);
            step(b1[f], gb);
        }
    }

public:
    TCN()
    {
        int n = 0;
        for (auto& a : w1) for (auto& b : a) for (auto& w : b) w = std::sin(float(++n) * 1.7f) / std::sqrt(float(W * L));
        for (auto& a : w2) for (auto& b : a) for (auto& w : b) w = std::sin(float(++n) * 1.7f) / std::sqrt(float(W * F));
        for (auto& a : wy) for (auto& w : a) w = std::sin(float(++n) * 1.7f) / std::sqrt(float(F));
        forward();
    }

    bool operator==(const TCN&) const = default;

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

// Usage: tcn <repetitions> <seed> [test]   (seeds the run; with a test number, runs only that test)
int main(int argc, char* argv[])
{
    using AGITB = sprogar::AGI::TestBed<TCN>;

    const size_t repetitions = argc > 1 ? std::stoul(argv[1]) : 10;
    if (argc > 3)
        return !AGITB::run((unsigned)std::stoul(argv[3]), (unsigned)std::stoul(argv[2]));
    if (argc > 2)
        sprogar::AGI::utils::rng.seed(std::stoul(argv[2]));
    AGITB::run(repetitions);
    return 0;
}

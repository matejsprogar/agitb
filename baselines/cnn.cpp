#include "../include/agitb.h"

#include <array>
#include <bitset>
#include <cmath>

// Baseline learner: a convolutional network over the input channels with a dense head, trained online.
//
//  - input: the last K inputs, seen as K feature maps over the L channels
//  - hidden: F feature maps, each a convolution (kernel width 3, zero padding) of the input maps, tanh
//  - output: one convolution (kernel width 3, zero padding) of the hidden maps, plus a dense path from the input window
//    with a bias per channel, sigmoid, thresholded at 1/2
//  - the convolution weights are shared across channel positions (translation equivariance); the dense path is not,
//    so the network can also learn position-specific inputs such as the start of a pattern after silence
//  - learning: on every step, one gradient step (cross-entropy) from the previous window towards the input that followed it
//  - prediction: the network's output for the current window, masked by the current input (#5)
//  - initial weights come from a fixed generator, so every instance starts the same (#1); fixed work per step (#12)
class MyAGI
{
    static constexpr int L = 10, K = 2, F = 8, W = 3;
    static constexpr float rate = 0.1f;

    using Maps = std::array<std::array<float, L>, F>;

    std::array<std::array<std::array<float, W>, K>, F> w1{};      // w1[f][k][d]: input map k -> hidden map f, offset d-1
    std::array<float, F> b1{};
    std::array<std::array<float, W>, F> w2{};                      // w2[f][d]: hidden map f -> output, offset d-1
    float b2 = 0;
    std::array<std::array<float, K * L>, L> v{};                  // v[i]: dense weights from the input window to output i
    std::array<float, L> c{};                                      // per-channel output bias

    std::array<std::bitset<L>, K> x{};                             // x[0] is the current input, x[1] the one before
    Maps h{};                                                      // hidden maps for the current window
    std::array<float, L> y{};                                      // output for the current window

    void forward()
    {
        for (int f = 0; f < F; ++f)
            for (int i = 0; i < L; ++i) {
                float s = b1[f];
                for (int k = 0; k < K; ++k)
                    for (int d = 0; d < W; ++d) {
                        const int j = i + d - 1;
                        if (j >= 0 && j < L && x[k][j]) s += w1[f][k][d];
                    }
                h[f][i] = std::tanh(s);
            }
        for (int i = 0; i < L; ++i) {
            float s = b2 + c[i];
            for (int k = 0; k < K; ++k)
                for (int j = 0; j < L; ++j)
                    if (x[k][j]) s += v[i][k * L + j];
            for (int f = 0; f < F; ++f)
                for (int d = 0; d < W; ++d) {
                    const int j = i + d - 1;
                    if (j >= 0 && j < L) s += w2[f][d] * h[f][j];
                }
            y[i] = 1.0f / (1.0f + std::exp(-s));
        }
    }

    // one gradient step: the current window should have predicted p
    void learn(const std::bitset<L>& p)
    {
        std::array<float, L> dy;
        for (int i = 0; i < L; ++i)
            dy[i] = y[i] - float(p[i]);

        Maps dh{};
        for (int i = 0; i < L; ++i) {
            b2 -= rate * dy[i];
            c[i] -= rate * dy[i];
            for (int k = 0; k < K; ++k)
                for (int j = 0; j < L; ++j)
                    if (x[k][j]) v[i][k * L + j] -= rate * dy[i];
            for (int f = 0; f < F; ++f)
                for (int d = 0; d < W; ++d) {
                    const int j = i + d - 1;
                    if (j < 0 || j >= L) continue;
                    dh[f][j] += dy[i] * w2[f][d];
                    w2[f][d] -= rate * dy[i] * h[f][j];
                }
        }
        for (int f = 0; f < F; ++f)
            for (int i = 0; i < L; ++i) {
                const float da = dh[f][i] * (1 - h[f][i] * h[f][i]);
                b1[f] -= rate * da;
                for (int k = 0; k < K; ++k)
                    for (int d = 0; d < W; ++d) {
                        const int j = i + d - 1;
                        if (j >= 0 && j < L && x[k][j]) w1[f][k][d] -= rate * da;
                    }
            }
    }

public:
    MyAGI()
    {
        for (int f = 0; f < F; ++f) {
            for (int k = 0; k < K; ++k)
                for (int d = 0; d < W; ++d)
                    w1[f][k][d] = 0.3f * std::sin(float(1 + f * K * W + k * W + d));
            for (int d = 0; d < W; ++d)
                w2[f][d] = 0.3f * std::cos(float(1 + f * W + d));
        }
        forward();
    }

    bool operator==(const MyAGI&) const = default;

    std::bitset<L> operator()(const std::bitset<L>& p)
    {
        learn(p);

        for (int k = K - 1; k > 0; --k)
            x[k] = x[k - 1];
        x[0] = p;
        forward();

        // predict the next input, never repeating a bit that is on now
        std::bitset<L> prediction;
        for (int i = 0; i < L; ++i)
            prediction[i] = y[i] > 0.5f && !p[i];
        return prediction;
    }
};

// Usage: cnn <repetitions> <seed> [test]   (seeds the run; with a test number, runs only that test)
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

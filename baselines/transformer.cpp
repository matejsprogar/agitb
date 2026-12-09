#include "../include/agitb.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <deque>
#include <vector>

// Baseline learner: a one-layer transformer decoder trained online.
//
//  - tokens: the last T inputs, one token per time step; a token is the input's L bits, embedded linearly into D
//    dimensions, plus a learned position embedding (positions counted from the newest token)
//  - one attention layer with NH heads, queried from the newest token, with a residual connection, followed by a
//    feed-forward layer (ReLU) with a residual connection; output: L sigmoid units, thresholded at 1/2
//  - learning: on every step, one gradient step (cross-entropy) that makes the window predict the input that followed it
//  - prediction: the network's output for the current window, masked by the current input (#5)
//  - initial weights come from a fixed generator, so every instance starts the same (#1); fixed work per step (#12)
class Transformer
{
    static constexpr int L = 10, T = 8, D = 32, NH = 2, DK = D / NH, FF = 64;
    static constexpr float rate = 0.05f;

    using Vec = std::vector<float>;
    using Mat = std::vector<float>;                                 // row-major

    Mat E = Mat(D * L), P = Mat(T * D);                             // token and position embeddings
    Mat Wq = Mat(D * D), Wk = Mat(D * D), Wv = Mat(D * D), Wo = Mat(D * D);
    Mat W1 = Mat(FF * D), W2 = Mat(D * FF);
    Vec b1 = Vec(FF), b2 = Vec(D);
    Mat Wy = Mat(L * D);
    Vec by = Vec(L);

    std::deque<std::bitset<L>> window;
    Vec y = Vec(L, 0.0f);

    struct Pass {
        int n;
        std::vector<Vec> e, k, v;                                   // per token
        Vec q, a, o, r, s, u, z, out;                               // a: NH * n attention weights
    };

    static Vec matvec(const Mat& W, const Vec& x, int rows, int cols)
    {
        Vec y(rows, 0.0f);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                y[i] += W[i * cols + j] * x[j];
        return y;
    }
    static void addouter(Mat& dW, const Vec& d, const Vec& x, int rows, int cols)
    {
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                dW[i * cols + j] += d[i] * x[j];
    }
    static Vec mattvec(const Mat& W, const Vec& d, int rows, int cols)
    {
        Vec x(cols, 0.0f);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                x[j] += W[i * cols + j] * d[i];
        return x;
    }

    Pass forward() const
    {
        Pass f;
        f.n = int(window.size());
        const float scale = 1.0f / std::sqrt(float(DK));
        for (int t = 0; t < f.n; ++t) {
            Vec e(D);
            const int pos = T - f.n + t;
            for (int i = 0; i < D; ++i) {
                e[i] = P[pos * D + i];
                for (int j = 0; j < L; ++j)
                    if (window[t][j]) e[i] += E[i * L + j];
            }
            f.e.push_back(e);
            f.k.push_back(matvec(Wk, e, D, D));
            f.v.push_back(matvec(Wv, e, D, D));
        }
        const Vec& last = f.e.back();
        f.q = matvec(Wq, last, D, D);
        f.a = Vec(NH * f.n);
        f.o = Vec(D, 0.0f);
        for (int h = 0; h < NH; ++h) {
            float mx = -1e30f;
            for (int t = 0; t < f.n; ++t) {
                float sc = 0;
                for (int i = h * DK; i < (h + 1) * DK; ++i)
                    sc += f.q[i] * f.k[t][i];
                f.a[h * f.n + t] = sc * scale;
                mx = std::max(mx, sc * scale);
            }
            float sum = 0;
            for (int t = 0; t < f.n; ++t)
                sum += f.a[h * f.n + t] = std::exp(f.a[h * f.n + t] - mx);
            for (int t = 0; t < f.n; ++t) {
                f.a[h * f.n + t] /= sum;
                for (int i = h * DK; i < (h + 1) * DK; ++i)
                    f.o[i] += f.a[h * f.n + t] * f.v[t][i];
            }
        }
        f.r = matvec(Wo, f.o, D, D);
        for (int i = 0; i < D; ++i)
            f.r[i] += last[i];
        f.s = matvec(W1, f.r, FF, D);
        f.u = Vec(FF);
        for (int i = 0; i < FF; ++i) {
            f.s[i] += b1[i];
            f.u[i] = std::max(0.0f, f.s[i]);
        }
        f.z = matvec(W2, f.u, D, FF);
        for (int i = 0; i < D; ++i)
            f.z[i] += b2[i] + f.r[i];
        f.out = matvec(Wy, f.z, L, D);
        for (int i = 0; i < L; ++i)
            f.out[i] = 1.0f / (1.0f + std::exp(-(f.out[i] + by[i])));
        return f;
    }

    // one gradient step: the window should have predicted p
    void learn(const std::bitset<L>& p)
    {
        if (window.empty())
            return;
        const Pass f = forward();
        const int n = f.n;
        const float scale = 1.0f / std::sqrt(float(DK));

        Vec dl(L);
        for (int i = 0; i < L; ++i)
            dl[i] = f.out[i] - float(p[i]);

        Mat dWy(L * D, 0.0f), dW1(FF * D, 0.0f), dW2(D * FF, 0.0f), dWo(D * D, 0.0f);
        Mat dWq(D * D, 0.0f), dWk(D * D, 0.0f), dWv(D * D, 0.0f), dE(D * L, 0.0f), dP(T * D, 0.0f);
        Vec dby = dl, db1(FF, 0.0f), db2(D, 0.0f);

        addouter(dWy, dl, f.z, L, D);
        const Vec dz = mattvec(Wy, dl, L, D);

        // feed-forward with residual
        Vec dr = dz;
        db2 = dz;
        addouter(dW2, dz, f.u, D, FF);
        Vec ds = mattvec(W2, dz, D, FF);
        for (int i = 0; i < FF; ++i)
            ds[i] = f.s[i] > 0 ? ds[i] : 0.0f;
        db1 = ds;
        addouter(dW1, ds, f.r, FF, D);
        const Vec dr2 = mattvec(W1, ds, FF, D);
        for (int i = 0; i < D; ++i)
            dr[i] += dr2[i];

        // attention with residual
        std::vector<Vec> de(n, Vec(D, 0.0f));
        for (int i = 0; i < D; ++i)
            de[n - 1][i] += dr[i];
        addouter(dWo, dr, f.o, D, D);
        const Vec dout = mattvec(Wo, dr, D, D);
        Vec dq(D, 0.0f);
        std::vector<Vec> dk(n, Vec(D, 0.0f)), dv(n, Vec(D, 0.0f));
        for (int h = 0; h < NH; ++h) {
            Vec da(n, 0.0f);
            float dot = 0;
            for (int t = 0; t < n; ++t) {
                const float at = f.a[h * n + t];
                for (int i = h * DK; i < (h + 1) * DK; ++i) {
                    dv[t][i] += at * dout[i];
                    da[t] += dout[i] * f.v[t][i];
                }
                dot += at * da[t];
            }
            for (int t = 0; t < n; ++t) {
                const float dsc = f.a[h * n + t] * (da[t] - dot) * scale;
                for (int i = h * DK; i < (h + 1) * DK; ++i) {
                    dq[i] += dsc * f.k[t][i];
                    dk[t][i] += dsc * f.q[i];
                }
            }
        }
        addouter(dWq, dq, f.e[n - 1], D, D);
        const Vec deq = mattvec(Wq, dq, D, D);
        for (int i = 0; i < D; ++i)
            de[n - 1][i] += deq[i];
        for (int t = 0; t < n; ++t) {
            addouter(dWk, dk[t], f.e[t], D, D);
            addouter(dWv, dv[t], f.e[t], D, D);
            const Vec a = mattvec(Wk, dk[t], D, D), b = mattvec(Wv, dv[t], D, D);
            const int pos = T - n + t;
            for (int i = 0; i < D; ++i) {
                const float g = de[t][i] + a[i] + b[i];
                dP[pos * D + i] += g;
                for (int j = 0; j < L; ++j)
                    if (window[t][j]) dE[i * L + j] += g;
            }
        }

        auto step = [](Vec& W, const Vec& dW) {
            for (std::size_t i = 0; i < W.size(); ++i)
                W[i] -= rate * std::clamp(dW[i], -1.0f, 1.0f);
        };
        step(Wy, dWy); step(by, dby); step(W2, dW2); step(b2, db2); step(W1, dW1); step(b1, db1);
        step(Wo, dWo); step(Wq, dWq); step(Wk, dWk); step(Wv, dWv); step(E, dE); step(P, dP);
    }

public:
    Transformer()
    {
        auto init = [](Vec& W, int fan_in, float phase) {
            const float s = 1.0f / std::sqrt(float(fan_in));
            for (std::size_t i = 0; i < W.size(); ++i)
                W[i] = s * std::sin(float(i) * 1.7f + phase);
        };
        init(E, L, 0.1f); init(P, D, 0.2f);
        init(Wq, D, 0.3f); init(Wk, D, 0.4f); init(Wv, D, 0.5f); init(Wo, D, 0.6f);
        init(W1, D, 0.7f); init(W2, FF, 0.8f); init(Wy, D, 0.9f);
    }

    bool operator==(const Transformer&) const = default;

    std::bitset<L> operator()(const std::bitset<L>& p)
    {
        learn(p);

        window.push_back(p);
        if (window.size() > T)
            window.pop_front();

        // predict the next input, never repeating a bit that is on now
        y = forward().out;
        std::bitset<L> prediction;
        for (int i = 0; i < L; ++i)
            prediction[i] = y[i] > 0.5f && !p[i];
        return prediction;
    }
};

// Usage: transformer <repetitions> <seed> [test]   (seeds the run; with a test number, runs only that test)
int main(int argc, char* argv[])
{
    using AGITB = sprogar::AGI::TestBed<Transformer>;

    const size_t repetitions = argc > 1 ? std::stoul(argv[1]) : 10;
    if (argc > 3)
        return !AGITB::run((unsigned)std::stoul(argv[3]), (unsigned)std::stoul(argv[2]));
    if (argc > 2)
        sprogar::AGI::utils::rng.seed(std::stoul(argv[2]));
    AGITB::run(repetitions);
    return 0;
}

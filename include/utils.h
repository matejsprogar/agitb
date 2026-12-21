/*
* Copyright 2024 Matej Sprogar <matej.sprogar@gmail.com>
*
* This file is part of AGITB - Artificial General Intelligence TestBed.
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with this program.  If not, see <https://www.gnu.org/licenses/>.
* */
#pragma once

#include <iostream>
#include <string>
#include <array>
#include <vector>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <numeric>
#include <bitset>
#include <format>
#include <algorithm>
#include <ranges>
#include <random>
#include <cassert>

namespace sprogar {

#define ASSERT(expression) (void)((!!(expression)) || \
                            (std::cerr << std::format("\n\n{} in {}:{}\n{}\n\nrng_seed: {}\n", \
                                red("Assertion failed"), __FILE__, __LINE__, #expression, utils::rng_seed), \
                            exit(-1), 0))

// UI helpers
inline std::string red(const char* msg) { return std::format("\033[91m{}\033[0m", msg); }
inline std::string green(const char* msg) { return std::format("\033[92m{}\033[0m", msg); }
inline std::string yellow(const char* msg) { return std::format("\033[93m{}\033[0m", msg); }

namespace AGI {
inline namespace utils {
    using time_t = size_t;

    static unsigned rng_seed = std::random_device{}();
    static std::mt19937 rng(rng_seed);

    template <typename M, typename T>
    concept InputPredictor = std::regular<M>
        and requires(M c, const T& t)
    {
        { c(t) } -> std::convertible_to<T>;
    };

    bool random(double p) { 
        std::bernoulli_distribution bd(p);
        return bd(rng); 
    }
    size_t random(size_t min, size_t max_inclusive)
    {
        std::uniform_int_distribution<size_t> dist(min, max_inclusive);
        return dist(rng);
    }
    // Returns an input with spikes at random positions with given probability, except where explicitly required to have none.
    template<typename Input, typename... Inputs>
    requires (std::same_as<Input, Inputs> && ...)
    Input random_p(double p, const Inputs&... turn_off)
    {
        Input input{};
        for (size_t i = 0; i < Input{}.size(); ++i)
            if (!(false | ... | turn_off[i]))
                input[i] = random(p);

        return input;
    }
    // Returns an input with spikes at random positions, except where explicitly required to have none.
    template<typename Input, typename... Inputs>
        requires (std::same_as<Input, Inputs> && ...)
    Input random(const Inputs&... turn_off)
    {
        return random_p<Input>(0.5, turn_off...);
    }

    template<typename Container>
    Container::const_reference random_element(const Container& container)
    {
        auto it = std::begin(container);
        std::advance(it, random(0, container.size() - 1));
        return *it;
    }

    template <typename Input>
    class InputSequence : public std::vector<Input>
    {
        using base = std::vector<Input>;
    public:
        enum random_tag { random = 0 };
        enum circular_random_tag { circular_random = 0 };
        enum trivial_tag { trivial = 0 };

        InputSequence() {}
        InputSequence(std::initializer_list<Input> il) : std::vector<Input>(il) {}

        // constructs a random sequence of inputs with a specified length.
        InputSequence(random_tag, size_t length, Input start=utils::random<Input>())
        {
            if (0 == length)
                return;

            base::reserve(length);

            base::push_back(start);
            while (base::size() < length)
                base::push_back(utils::random<Input>(base::back()));
        }
        // constructs a random sequence of inputs with a specified length, exhibiting a circular property 
        // where the first input incorporates refractory periods for the last input in the sequence.
        InputSequence(circular_random_tag, size_t length, Input start=utils::random<Input>()) : InputSequence(random, length, start) {
            base::pop_back();
            base::push_back(utils::random<Input>(base::back(), base::front()));
        }

        // constructs a sequencerhythm x y x y ... z with a specified length
        InputSequence(trivial_tag, size_t length)
        {
            base::resize(length);
            base::back() = Input(1);
        }
     };

    template <typename ModelUnderTest, typename InputType, size_t SimulatedInfinity>
    requires InputPredictor<ModelUnderTest, InputType>
    class Model
    {
        
    public:
        using Input = InputType;
        using InputSequence = utils::InputSequence<Input>;

        enum random_tag { random = 0 };

        Model() = default;
        Model(const Model& src) = default;
        Model(Model&& src) = default;
        Model& operator=(const Model& src) = default;
        bool operator==(const Model& rhs) const = default;

        //template<typename... Args>
        //Model(Args&&... args) : model(std::forward<Args>(args)...) {}

        // Constructs a randomly initialized model by feeding it with random inputs.
        Model(random_tag, const time_t warm_up) : Model()
        {
            *this << InputSequence(InputSequence::random, warm_up);
        }
        Model(random_tag) : Model(random, utils::random(0, SimulatedInfinity))
        {
        }
        
        //////////////
        Input operator ()(const Input& p) { return current_prediction = model(p); }
        Model& operator << (const Input& p) { current_prediction = model(p); return *this; }
        ////////////////
        const Input& get_prediction() const { return current_prediction; }
        const Input& operator ()() const { return current_prediction; }

        // Sequentially feeds each element of the range to the target.
        template <std::ranges::range Range>
            //requires std::same_as<std::ranges::range_value_t<Range>, Input>
        Model& operator << (Range&& range)
        {
            for (auto&& elt : range)
                *this << elt;
            return *this;
        }

        auto learn_anything(const size_t length)
        {
            const Model starting_point = *this;
            for (size_t attempt = 0; attempt < SimulatedInfinity; ++attempt) {
                const InputSequence seq(InputSequence::circular_random, length);
                const auto time = time_to_learn(seq);
                if (time < SimulatedInfinity)
                    return std::make_pair(time, seq);

                Model M;
                if (M.learn(seq))
                    break;
                
                *this = starting_point;
            }
            return std::make_pair(SimulatedInfinity, InputSequence());
        }

        // Constructs an adult: a model that has reached its capacity (see #6a).
        // Every run lives the same life, which keeps failures reproducible; the caller's random state is left untouched.
        static Model adult(const size_t length)
        {
            const auto rng_state = rng;
            rng.seed();

            Model M, S;
            for (size_t adaptations=0;
                M.learn_anything(length).first != SimulatedInfinity and adaptations < SimulatedInfinity; 
                ++adaptations) 
            {
                S = M;
            }

            rng = rng_state;
            return S;
        }

        // Adapts the model to the given input sequence and returns the number of observations needed to learn the sequence.
        size_t time_to_learn(const InputSequence& inputs)
        {
            for (size_t iteration = 0; iteration < SimulatedInfinity; ++iteration) {
                if (process(inputs) == inputs)
                    return iteration;
            }
            return SimulatedInfinity;
        }

        // Adapts the model to the given input sequence and returns true if perfect prediction is achieved.
        bool learn(const InputSequence& inputs)
        {
            return time_to_learn(inputs) < SimulatedInfinity;
        }

        bool behaves_identically(Model& B)
        {
            Input x = utils::random<Input>();
            for (size_t i = 0; i < SimulatedInfinity; ++i)
            {
                if ((*this)(x) != B(x))
                    return false;
                x = utils::random<Input>(x);
            }
            return true;
        }

        // Feeds the model its own predictions to generate a sequence of predictions.
        auto generate(size_t length)
        {
            return std::views::iota(std::size_t{ 0 }, length)
                | std::views::transform([&](std::size_t) {
                const Input prediction = get_prediction();
                *this << prediction;
                return prediction;
                    });
        }
        
        // Modifies the model by processing the given inputs and returns its corresponding predictions.
        InputSequence process(const InputSequence& inputs)
        {
            InputSequence predictions; predictions.reserve(inputs.size());

            for (const Input& in : inputs) {
                predictions.push_back(get_prediction());
                *this << in;
            }
            return predictions;
        }

    private:
        ModelUnderTest model;
        Input current_prediction;
    };
 
    template <typename Func, typename time_units=std::chrono::microseconds>
    time_t time_it(Func&& f) 
    {
        const auto start = std::chrono::steady_clock::now();
        f();
        const auto stop = std::chrono::steady_clock::now();
        return (time_t)std::chrono::duration_cast<time_units>(stop - start).count();
    }

    template <typename Input, typename Rule>
    bool ARP_admissible(const Input x, const Rule rule) {
        return (x & rule(x)).none();
    };

    // Returns an admissible input with 2 bits set and non-empty continuation under the rule.
    template <typename Input, typename Rule>
    Input random_question(const Rule rule) {
        Input x = utils::random<Input>();
        while (x.count() != 2 or rule(x).none() or !ARP_admissible(x, rule))
            x = utils::random<Input>();
        return x;
    };

    template <typename Input, typename Rule>
    bool equivalent(Input x, const Input question, const Rule rule) {
        ASSERT(0 == rule(0));
        for (; x.any(); x = rule(x))
            if (x == question)
                return true;   
        return false;
    }


    // Returns a range of admissible inputs distinct from the given question.
    template <size_t N, typename Rule>
    auto world_samples(const std::bitset<N> question, const Rule rule) {
        std::vector<std::bitset<N>> world;

        world.reserve(1 << (N-1));
        for (unsigned i = 1; i < (1<<N)-1; ++i) {
            std::bitset<N> x{ i };
            if (!equivalent(x, question, rule)          // x0 != question, x1 != question, ...
                and ARP_admissible(x, rule)             // ARP requirement #5
                and rule(x).any()                       // avoid empty x continuations
                //and (x & question) == question        // x must completely overlap the question
                and x.count() >= question.count()+2)    // two or more additional bits are not just noise
                    {
                        world.push_back(x);
                    }
        }
        return world;
    }

    template <size_t N>
    struct random_scrambler
    {
        using Input = std::bitset<N>;
        std::array<size_t, Input().size()> order;
        random_scrambler() {
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), utils::rng);
        }
        Input operator()(const Input x) const { 
            Input y; 
            for (size_t i = 0; i < Input().size(); ++i)
                y[order[i]] = x[i]; 
            return y; 
        };
    };
    // Has experience fixed rule(question) for every rule in which each output bit depends on at most K input channels?
    template <typename Input, size_t K>
    struct local_evidence
    {
        static constexpr size_t N = Input().size();
        std::vector<std::pair<Input, Input>> shown;
        const Input question;
        Input(*rule)(const Input);

        local_evidence(Input q, Input(*r)(const Input)) : question(q), rule(r) {}

        void operator+=(const Input x) {
            shown.push_back({ x, rule(x) });
        }

        bool suffices() const {
            for (size_t j = 0; j < N; ++j) {
                int answer = -1;                                         // value of bit j that all explanations agree on
                for (unsigned long S = 0; S < (1ul << N); ++S) {         // every set of at most K input channels
                    if (std::popcount(S) > int(K)) continue;
                    std::map<size_t, bool> f;                     // bit j as a function of the channels in S
                    bool explains = true;
                    for (const auto& [x, y] : shown) {
                        auto [it, new_pattern] = f.emplace(x.to_ulong() & S, y[j]);
                        explains &= new_pattern or it->second == y[j];
                    }
                    if (!explains) continue;                             // S cannot explain bit j
                    auto it = f.find(question.to_ulong() & S);
                    if (it == f.end()) return false;                     // S explains bit j but never saw the question's pattern
                    if (answer == -1) answer = it->second;
                    else if ((bool)answer != it->second) return false;   // two explanations disagree
                }
            }
            return true;
        }
    };


    double McNemar_z(int a, int b, double gain=10) {
        return (a - gain * b) / std::sqrt(gain * (a + b));
    }

    template <unsigned N>
    struct BitPrint
    {
        std::bitset<N> val;
        BitPrint(std::bitset<N> x) : val(x) {}
        friend std::ostream& operator << (std::ostream& os, const BitPrint& x)
        {
            for (int i = 9; i >= 0; --i)
                os << x.val[i] << ' ';
            os << x.val.to_ulong();
            return os;
        }
    };

}   // utils
}   // AGI
}   // sprogar

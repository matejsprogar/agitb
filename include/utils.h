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
                    return iteration * inputs.size();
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
    bool ARP_admissible(const Input x, Rule rule) {
        return (x & rule(x)).none();
    };

    // Returns a non-empty, admissible input under the given rule that yields a non-empty continuation.
    template <typename Input, typename Rule>
    Input nontrivial_random_input(Rule rule) {
        Input x = utils::random<Input>();;
        while (rule(x).none() or !ARP_admissible(x, rule))
            x = utils::random<Input>();
        return x;
    };

    // Returns a non-trivial input with at least 8 unset bits, allowing for at least 256 possible continuations.
    template <typename Input, typename Rule>
    Input random_prefix(Rule rule) {
        Input x = nontrivial_random_input<Input>(rule);
        while (x.count() > x.size() - 8)
            x = nontrivial_random_input<Input>(rule);
        return x;
    };

    // Returns an admissible, non-identical input that includes the given one.
    template <typename Input, typename Rule>
    auto inclusive_samples(const Input on, Rule rule) {
        std::vector<Input> inclusions;
        for (auto i = Input{~0ull}.to_ulong(); i > 0; --i) {
            Input x(i);
            if ((x & on) == on and ARP_admissible(x, rule))
                inclusions.push_back(x);
        }
        return inclusions;
    };

    // Returns a non-empty admissible input that excludes all bits from the given input.
    template <typename Input, typename Rule>
    auto exclusive_samples(const Input off, Rule rule) {
        std::vector<Input> exclusions;
        for (auto i = Input{~0ull}.to_ulong(); i > 0; --i) {
            Input x(i);
            if ((x & off).none() and ARP_admissible(x, rule))
                exclusions.push_back(x);
        }
        return exclusions;
    };

    double McNemar_z(int a, int b, double gain=10) {
        return (a - gain * b) / std::sqrt(gain * (a + b));
    }

}   // utils
}   // AGI
}   // sprogar

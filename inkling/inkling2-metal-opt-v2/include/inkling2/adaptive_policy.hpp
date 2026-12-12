#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace inkling2 {

// Cost-aware lossless adaptive speculative tree policy for Inkling-2-Mini (128-expert top-8 MoE).
//
// Because active expert union scales sub-linearly with batch size M:
//   E[U(M)] = 128 * (1 - (120/128)^M)
// verifying M=8 on low-confidence tokens wastes ~2.2-2.6x more DRAM bandwidth than M=1..4.
// Given DSpark's per-node conditional probabilities and cumulative path probabilities, any
// connected subtree T_k of size k rooted at node 0 has exact expected emitted tokens:
//   E[tokens(T_k)] = 1 + sum_{j=1}^{k-1} P_cal(path to sel[j])
// Picking k* = argmax_{1 <= k <= max_nodes} E[tokens(T_k)] / (draft_ms + cost_ms(k))
// maximizes net tok/s while remaining 100% lossless (identical greedy output to M=1).
class AdaptiveTreePolicy {
public:
    static constexpr int kMaxM = 16;
    static constexpr int kBins = 8;

    explicit AdaptiveTreePolicy(bool q8_dense = true, int max_m = 8, double draft_ms_prior = 1.20)
        : max_m_(std::clamp(max_m, 1, kMaxM)), draft_ms_(draft_ms_prior) {
        // Physics-derived M5 Max MoE verify cost prior (ms) calibrated from E[U(M)] + dense + unembed.
        // Observed round verify times rapidly replace the prior via EMA.
        const double base_fixed = q8_dense ? 6.2 : 9.8;    // dense + unembed + attn + ctrl + glue
        const double moe_per_u  = 0.34;                    // ~3.5-4.0 ms at U=8, ~17.5 ms at U=51.6
        for (int m = 1; m <= kMaxM; ++m) {
            const double eu = 128.0 * (1.0 - std::pow(120.0 / 128.0, static_cast<double>(m)));
            // M=1 uses specialized GEMV (slightly cheaper fixed overhead)
            const double f = (m == 1) ? (q8_dense ? 5.2 : 7.8) : base_fixed;
            cost_ms_[static_cast<size_t>(m)] = f + moe_per_u * eu;
            cost_n_[static_cast<size_t>(m)] = 0.0;
        }
        bin_ok_.fill(0.0);
        bin_n_.fill(0.0);
    }

    // Override initial cost curve with measured microbenchmark values (M=1, M=8, M=16).
    void seed_costs(double m1_ms, double m8_ms, double m16_ms, double draft_ms) {
        if (draft_ms > 0.0) draft_ms_ = draft_ms;
        if (m1_ms <= 0.0 || m8_ms <= 0.0) return;
        const double eu1 = 8.0;
        const double eu8 = 128.0 * (1.0 - std::pow(120.0 / 128.0, 8.0));
        const double slope = std::max(0.1, (m8_ms - m1_ms) / (eu8 - eu1));
        cost_ms_[1] = m1_ms;
        for (int m = 2; m <= 8; ++m) {
            const double eu = 128.0 * (1.0 - std::pow(120.0 / 128.0, static_cast<double>(m)));
            cost_ms_[static_cast<size_t>(m)] = m1_ms + slope * (eu - eu1);
        }
        if (m16_ms > m8_ms) {
            const double eu16 = 128.0 * (1.0 - std::pow(120.0 / 128.0, 16.0));
            const double slope2 = (m16_ms - m8_ms) / (eu16 - eu8);
            for (int m = 9; m <= kMaxM; ++m) {
                const double eu = 128.0 * (1.0 - std::pow(120.0 / 128.0, static_cast<double>(m)));
                cost_ms_[static_cast<size_t>(m)] = m8_ms + slope2 * (eu - eu8);
            }
        }
    }

    double calibrate_prob(float p) const {
        const double pc = std::clamp(static_cast<double>(p), 0.0, 1.0);
        const int b = prob_bin(p);
        constexpr double kPriorN = 8.0;
        return (bin_ok_[static_cast<size_t>(b)] + kPriorN * pc) /
               (bin_n_[static_cast<size_t>(b)] + kPriorN);
    }

    double verify_cost_ms(int m) const {
        return cost_ms_[static_cast<size_t>(std::clamp(m, 1, kMaxM))];
    }

    double round_cost_ms(int m, bool include_draft = true) const {
        return (include_draft ? draft_ms_ : 0.0) + verify_cost_ms(m);
    }

    // Choose optimal subtree size k* in [1..n_ordered] given the best-first ordered calibrated
    // cumulative acceptance probabilities cum_p[0..n_ordered-1] (with cum_p[0] = 1.0).
    int choose_tree_size(const double* cum_p, int n_ordered) const {
        const int cap = std::min(n_ordered, max_m_);
        if (cap <= 1) return 1;
        double exp_tok = 1.0;
        double best_rate = exp_tok / round_cost_ms(1, true);
        int best_m = 1;
        for (int m = 2; m <= cap; ++m) {
            exp_tok += cum_p[m - 1];
            const double rate = exp_tok / round_cost_ms(m, true);
            if (rate > best_rate) {
                best_rate = rate;
                best_m = m;
            }
        }
        return best_m;
    }

    // Observe actual round outcome to update online verify latency EMA and probability calibration.
    void observe_round(int m, double verify_ms, double draft_ms,
                       const float* tested_probs, const bool* tested_accepted, int n_tested) {
        if (draft_ms > 0.0) {
            draft_ms_ = 0.85 * draft_ms_ + 0.15 * draft_ms;
        }
        const int mc = std::clamp(m, 1, kMaxM);
        if (verify_ms > 0.0) {
            const double n = cost_n_[static_cast<size_t>(mc)];
            const double w = std::max(0.15, 1.0 / (n + 3.0));
            cost_ms_[static_cast<size_t>(mc)] = (1.0 - w) * cost_ms_[static_cast<size_t>(mc)] + w * verify_ms;
            cost_n_[static_cast<size_t>(mc)] = n + 1.0;
        }
        constexpr double kDecay = 0.985;
        for (int i = 0; i < n_tested; ++i) {
            const int b = prob_bin(tested_probs[i]);
            bin_ok_[static_cast<size_t>(b)] = kDecay * bin_ok_[static_cast<size_t>(b)] + (tested_accepted[i] ? 1.0 : 0.0);
            bin_n_[static_cast<size_t>(b)] = kDecay * bin_n_[static_cast<size_t>(b)] + 1.0;
        }
    }

private:
    static int prob_bin(float p) {
        static constexpr float kEdges[kBins - 1] = {0.25f, 0.45f, 0.65f, 0.80f, 0.90f, 0.96f, 0.99f};
        int b = 0;
        while (b < kBins - 1 && p >= kEdges[b]) ++b;
        return b;
    }

    int max_m_ = 8;
    double draft_ms_ = 1.20;
    std::array<double, kMaxM + 1> cost_ms_ {};
    std::array<double, kMaxM + 1> cost_n_ {};
    std::array<double, kBins> bin_ok_ {};
    std::array<double, kBins> bin_n_ {};
};

}  // namespace inkling2

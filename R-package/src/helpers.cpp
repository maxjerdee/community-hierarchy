// See helpers.h.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "globals.h"
#include "helpers.h"

double davidson_log_z(double s_a, double s_b, double log_nu) {
    const double t = davidson_log_draw(s_a, s_b, log_nu);
    const double mx = std::max(std::max(s_a, s_b), t);
    return mx + std::log(std::exp(s_a - mx) + std::exp(s_b - mx) + std::exp(t - mx));
}

// Value consistency check: compare the recomputed (actual) and the cached
// (bookkeeping) value; with throw_error, fail when
//     |actual - bookkeeping| > tolerance + NUMERICAL_CHECK_REL_TOL * |actual|
// or either is NaN.  The relative part covers the round-off of incremental
// updates on large totals and, unlike the former tolerance * actual, also
// applies to negative values (H_W, H_Adir).  Returns actual (repairs the cache).
double value_check(double actual, double bookkeeping, double tolerance, bool throw_error,
                   const std::string& name) {
    const double diff = std::abs(actual - bookkeeping);
    if (throw_error && (std::isnan(actual) || std::isnan(bookkeeping) ||
                        (actual != bookkeeping &&
                         !(diff <= tolerance + NUMERICAL_CHECK_REL_TOL * std::abs(actual))))) {
        throw std::runtime_error("Bookkeeping mismatch for " + name +
                                 ": cached=" + std::to_string(bookkeeping) +
                                 ", actual=" + std::to_string(actual));
    }
    return actual;
}

// Helpers specific to this package: the Davidson outcome probabilities of an
// interaction and the bookkeeping check.  The generic math is in distributions.h.

#ifndef HELPERS_H
#define HELPERS_H

#include <string>

// Outcomes of an interaction between a and b, scores s_a and s_b, in Davidson's
// (1970, J. Am. Stat. Assoc. 65:317) extension of Bradley-Terry to draws:
//     P(a beats b) = e^{s_a} / Z,   P(draw) = nu e^{(s_a + s_b)/2} / Z,
//     Z = e^{s_a} + e^{s_b} + nu e^{(s_a + s_b)/2}.
// With log_nu = log(nu) (-inf for nu = 0, plain Bradley-Terry):
//     log P(a beats b) = s_a - davidson_log_z(...),
//     log P(draw)      = davidson_log_draw(...) - davidson_log_z(...).
inline double davidson_log_draw(double s_a, double s_b, double log_nu) {
    return log_nu + s_a / 2.0 + s_b / 2.0;
}
double davidson_log_z(double s_a, double s_b, double log_nu);

// Value consistency check: with throw_error, throw if
// |actual - bookkeeping| > tolerance + NUMERICAL_CHECK_REL_TOL * |actual| (or NaN);
// returns actual
double value_check(double actual, double bookkeeping, double tolerance, bool throw_error,
                   const std::string& name);

#endif  // HELPERS_H

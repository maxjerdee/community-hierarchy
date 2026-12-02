#include "globals.h"

// Default-constructed: every MCMC constructor seeds it (MCMC_core.cpp).
thread_local std::mt19937 rng;

int MERGE_SPLIT_MOVES = 7;                   // merge | split | joint

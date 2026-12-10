#pragma once
// Counters of the host-only fake Neuron runtime (fake_nrt.cpp), for host tests.
#include <cstddef>
#include <map>
#include <string>

namespace fake_nrt {
struct Stats {
    std::map<std::string, int> executions; // by fake graph kind
    size_t allocations = 0;
};
Stats &stats();
void reset();
} // namespace fake_nrt

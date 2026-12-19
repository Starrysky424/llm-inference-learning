#pragma once

#include <cstdlib>
#include <iostream>

#define SERVING_CHECK(condition)                                                                         \
    do {                                                                                                 \
        if (!(condition)) {                                                                              \
            std::cerr << "CHECK failed: " #condition << " at " << __FILE__ << ":" << __LINE__ << '\n';  \
            std::exit(1);                                                                                \
        }                                                                                                \
    } while (false)

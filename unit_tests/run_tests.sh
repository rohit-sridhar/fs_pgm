#!/bin/bash
# -*- coding: utf-8 -*-

# File:
# Date: 10-12-2026
# Last Modified:

# Description
#   

pip install -e .
cmake -S . -B pgm/unit-tests -DBUILD_CPP_TESTS=ON
cmake --build pgm/unit-tests --target utils_tests distributions_tests -j
ctest --test-dir pgm/unit-tests --output-on-failure


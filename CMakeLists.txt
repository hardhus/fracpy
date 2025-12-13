cmake_minimum_required(VERSION 3.15)
project(fracpy_backend)

# Set C++ Standard
set(CMAKE_CXX_STANDARD 14)

# 1. Find pybind11
# scikit-build-core handles the inclusion of pybind11 automatically.
find_package(pybind11 REQUIRED)

# 2. Define Source Files
# We explicitly list all source files including the newly renamed GrunwaldLetnikov.
set(SOURCE_FILES
    src_cpp/main.cpp
    src_cpp/utils.hpp
    src_cpp/GrunwaldLetnikov.cpp
    src_cpp/Caputo.cpp
    src_cpp/FDESolver.cpp
)

# 3. Create the Python Module
# This creates the target '_fracpy_backend' using the specified sources.
pybind11_add_module(_fracpy_backend MODULE ${SOURCE_FILES})

# 4. Installation Instruction
# This is the most important part for packaging.
# It tells the build system to put the compiled binary into the 'fracpy' directory
# inside the final wheel/package, not your source folder.
install(TARGETS _fracpy_backend DESTINATION fracpy)
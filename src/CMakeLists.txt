# OpenBLAS
find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENBLAS REQUIRED IMPORTED_TARGET openblas)

# MPI
find_package(MPI REQUIRED COMPONENTS CXX)

# Benchmark
add_executable(cgrad cgrad.cpp linalg.cpp mmio.cpp solver.cpp)
target_link_libraries(cgrad PRIVATE MPI::MPI_CXX PkgConfig::OPENBLAS)

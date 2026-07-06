# BFGS

A C++20 implementation of the [Broyden–Fletcher–Goldfarb–Shanno (BFGS)
algorithm](https://en.wikipedia.org/wiki/Broyden%E2%80%93Fletcher%E2%80%93Goldfarb%E2%80%93Shanno_algorithm).

Vibed from [Scipy](https://github.com/scipy/scipy/tree/main) and [MINPACK-2](https://ftp.mcs.anl.gov/pub/MINPACK-2/csrch/). Inspired by
[github.com/flatironinstitute/walnuts](https://github.com/flatironinstitute/walnuts/tree/main). Modified to my liking.

## Licensing

This project is distributed under a [BSD-3](https://opensource.org/license/BSD-3-clause) license, while trying my best to respect the [Scipy BSD-3 license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) and the [MINPACK-2 license](https://spdx.github.io/license-list-data/Minpack.html).

## Dependencies

The dependencies are automatically handled through CMake.

### build

* [Eigen C++ template library for linear algebra](https://eigen.tuxfamily.org/index.php?title=Main_Page)
([MPLv2 licensed](https://www.mozilla.org/en-US/MPL/2.0/))

### examples

One example using the [Rosenbrock
function](https://en.wikipedia.org/wiki/Rosenbrock_function) located
in `examples/rosenbrock.cpp` has no extra dependencies.

There is a template for Stan, via BridgeStan, examples located in
`examples/stan_cli.cpp` which requires the following libraries.

* [BridgeStan](https://github.com/roualdes/bridgestan)  ([BSD-3
licensed](https://opensource.org/license/bsd-3-clause))

* [CLI11](https://github.com/CLIUtils/CLI11)  ([BSD-3
licensed](https://opensource.org/license/bsd-3-clause))

### tests

* [Google test](https://github.com/google/googletest) ([BSD-3
licensed](https://opensource.org/license/bsd-3-clause))

## Compile

```bash
cmake -S . -B build # -DBFGS_BUILD_EXAMPLES=OFF by default
cmake --build build
./build/examples/rosenbrock
```

## Run Stan examples

```bash
cmake -S . -B build -DBFGS_BUILD_STAN_EXAMPLES
cmake --build build
```

If you compile the examples using `-DBFGS_BUILD_STAN_EXAMPLES`, the
arguments to the command line interface are a shared object compiled
by BridgeStan and a json file storing the data for the Stan program.
See [BridgeStan](https://github.com/roualdes/bridgestan) for more
details on building and creating a share object library.

The `stan` folder contains two such example Stan programs. Once a
BridgeStan compiled shared object file has been created, run the Stan
based examples as

```bash
./build/examples/stan_cli ./stan/normal_model.so ./stan/normal.json
```

## Run tests

The test suite uses GoogleTest and is opt-in. CMake first tries
`find_package(GTest)`. If no system package is available, it can fetch
GoogleTest automatically.

```bash
cmake -S . -B build -DBFGS_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Clean up

Delete the build directory.

## Basic use

Copy `include/bfgs.hpp` into your local project, add the
[Eigen](https://eigen.tuxfamily.org/index.php?title=Main_Page)
dependency, and compile with C++20.

CMake based builds should be able to depend on the `bfgs` library
target.

```cpp
// write function value and gradient to output parameters
void fg(const Eigen::VectorXd& x, double& value, Eigen::VectorXd& grad) {
  value = x.squaredNorm();
  grad = 2.0 * x;
};

Eigen::VectorXd x0(2);
x0 << 3.0, -4.0;

bfgs::BfgsOptions options = {.gtol = 1e-8}; // defaults to 1e-5
bfgs::BfgsResult result = bfgs::bfgs(fg, x0, options);
```

## Documentation

All documentation is written Doxygen style within `include/bfgs.hpp`.

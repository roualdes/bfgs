if(BFGS_BUILD_STAN)
  FetchContent_Declare(cli11
    GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
    GIT_TAG        v2.5.0
  )
  FetchContent_MakeAvailable(cli11)

  add_executable(stan_cli stan_cli.cpp)
  target_link_libraries(stan_cli PRIVATE bfgs::bfgs BridgeStan::BridgeStan CLI11::CLI11)
  target_compile_options(stan_cli PRIVATE -Wall)
endif()

add_executable(rosenbrock rosenbrock.cpp)
target_link_libraries(rosenbrock PRIVATE bfgs::bfgs)
target_compile_options(rosenbrock PRIVATE -Wall)

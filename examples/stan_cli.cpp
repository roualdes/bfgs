#include "bfgs.hpp"
#include "load_stan.hpp"

#include <CLI/CLI.hpp>
#include <Eigen/Dense>

#include <string>
#include <utility>

int main(int argc, char** argv) {
  std::string lib;
  std::string data;

  // parse from command line with CLI11
  {
    CLI::App app{"Run BFGS on a Stan model"};

    app.add_option("model", lib,
                   "Path to the Stan model library (.so from BridgeStan)")
      ->required()
      ->check(CLI::ExistingFile);

    app.add_option("data", data,
                   "Path to the Stan model data (.json, optional)")
      ->check(CLI::ExistingFile);

    CLI11_PARSE(app, argc, argv);
  }

  // Stan Model requires init seed for RNG,
  // even if not needed for minimization
  unsigned int seed = 0;
  DynamicStanModel model(lib.c_str(), data.c_str(), seed);
  std::cout << "Model: " << lib << std::endl;

  Eigen::Index D = static_cast<long>(model.unconstrained_dimensions());
  std::cout << "Dimensions: " << D << std::endl;;

  auto fg = [&](Eigen::VectorXd q) -> std::pair<double, Eigen::VectorXd>{
    double ld;
    Eigen::VectorXd grad = Eigen::VectorXd::Zero(D);
    model.logp_grad(q, ld, grad);
    ld = -ld;
    grad = -grad;
    return {ld, std::move(grad)};
  };

  Eigen::VectorXd init = Eigen::VectorXd::Zero(D);
  auto out = bfgs::bfgs(fg, init);

  Eigen::VectorXd x_c = Eigen::VectorXd::Zero(D);
  model.constrain_draw(out.x, x_c);

  std::cout << "(unconstrained) x*: " << out.x << std::endl;
  std::cout << "(constrained) x_c*: " << x_c << std::endl;
  std::cout << "f(x*): " << out.fun << std::endl;
  std::cout << "||grad(x*)||: " << out.jac.lpNorm<2>() << std::endl;
  std::cout << "nit: " << out.nit << std::endl;
  std::cout << "nfev: " << out.nfev << std::endl;

  return 0;
}

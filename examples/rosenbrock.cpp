#include "bfgs.hpp"

#include <Eigen/Dense>

#include <iostream>
#include <utility>

using Vector = Eigen::VectorXd;

double rosen(const Vector& x) {
    double value = 0.0;
    for (Eigen::Index i = 0; i + 1 < x.size(); ++i) {
        const double t1 = x[i + 1] - x[i] * x[i];
        const double t2 = 1.0 - x[i];
        value += 100.0 * t1 * t1 + t2 * t2;
    }
    return value;
}

Vector grad_rosen(const Vector& x) {
    Vector g = Vector::Zero(x.size());
    if (x.size() == 0) {
        return g;
    }
    if (x.size() == 1) {
        g[0] = -2.0 * (1.0 - x[0]);
        return g;
    }

    g[0] = -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]);
    for (Eigen::Index i = 1; i + 1 < x.size(); ++i) {
        g[i] = 200.0 * (x[i] - x[i - 1] * x[i - 1])
             - 400.0 * (x[i + 1] - x[i] * x[i]) * x[i]
             - 2.0 * (1.0 - x[i]);
    }
    g[x.size() - 1] = 200.0 * (x[x.size() - 1] - x[x.size() - 2] * x[x.size() - 2]);
    return g;
}

std::pair<double, Vector> fg(const Vector& x) {
  Vector grad = grad_rosen(x);
  return {rosen(x), std::move(grad)};
}

int main() {
    Vector x0(5);
    x0 << 1.3, 0.7, 0.8, 1.9, 1.2;

    bfgs::BfgsOptions options = {.gtol = 1e-8};
    bfgs::BfgsResult result = bfgs::bfgs(fg, x0, options);

    std::cout << "message: " << result.message << std::endl;
    std::cout << "x*: " << result.x << std::endl;
    std::cout << "f(x*): " << result.fun << std::endl;
    std::cout << "||grad(x*)||: " << result.jac.norm() << std::endl;
    std::cout << "nit: " << result.nit << std::endl;
    std::cout << "nfev: " << result.nfev << std::endl;

    return 0;
}

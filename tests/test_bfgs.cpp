#include <gtest/gtest.h>

#include "bfgs.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;

using Objective = std::function<double(const Vector &)>;
using Gradient = std::function<Vector(const Vector &)>;

using FG = std::function<void(const Vector&, double&, Vector&)>;

void ExpectVectorNear(const Vector& actual, const Vector& expected, double atol) {
  ASSERT_EQ(actual.size(), expected.size());
  for (Eigen::Index i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], atol) << "at vector index " << i;
  }
}

void ExpectMatrixSymmetric(const Matrix& matrix, double atol) {
  ASSERT_EQ(matrix.rows(), matrix.cols());
  for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
    for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
      EXPECT_NEAR(matrix(i, j), matrix(j, i), atol)
        << "at matrix entry (" << i << ", " << j << ")";
    }
  }
}

Vector RosenbrockStart() {
  Vector x0(5);
  x0 << 1.3, 0.7, 0.8, 1.9, 1.2;
  return x0;
}

double rosenb(const Vector& x) {
  double result = 0.0;
  for (Eigen::Index i = 0; i + 1 < x.size(); ++i) {
    const double t1 = x[i + 1] - x[i] * x[i];
    const double t2 = 1.0 - x[i];
    result += 100.0 * t1 * t1 + t2 * t2;
  }
  return result;
}

Vector grad_rosenb(const Vector& x) {
  Vector grad = Vector::Zero(x.size());
  if (x.size() == 0) {
    return grad;
  }
  if (x.size() == 1) {
    grad[0] = -2.0 * (1.0 - x[0]);
    return grad;
  }

  grad[0] = -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]);
  for (Eigen::Index i = 1; i + 1 < x.size(); ++i) {
    grad[i] = 200.0 * (x[i] - x[i - 1] * x[i - 1])
      - 400.0 * x[i] * (x[i + 1] - x[i] * x[i])
      - 2.0 * (1.0 - x[i]);
  }
  grad[x.size() - 1] = 200.0 * (x[x.size() - 1] - x[x.size() - 2] * x[x.size() - 2]);
  return grad;
}

void rosenbrock(const Vector& x, double& value, Vector& grad) {
  value = rosenb(x);
  grad = grad_rosenb(x);
}

Vector ZakharovStart() {
  Vector x0(5);
  x0 << 0.48,  0.01,  1.61,  0.81, -1.43;
  return x0;
}

double zak(const Vector& x) {
  const Eigen::Index D = x.size();

  double s = 0.0;
  for (Eigen::Index i = 0; i < D; ++i) {
    s += 0.5 * (i + 1) * x[i];
  }

  double s2 = s * s;
  return x.squaredNorm() + s2 + s2 * s2;
}

Vector grad_zak(const Vector& x) {
  const Eigen::Index D = x.size();

    double s = 0.0;
    for (Eigen::Index i = 0; i < D; ++i) {
        s += 0.5 * (i + 1) * x[i];
    }

    Vector g(D);
    for (Eigen::Index i = 0; i < D; ++i) {
        double idx = i + 1;
        g[i] = 2.0 * x[i] + idx * s + 2.0 * idx * s * s * s;
    }

    return g;
}

void zakharov(const Vector& x, double& value, Vector& grad) {
  value = zak(x);
  grad = grad_zak(x);
}

struct EntropyFixture {
  Matrix features;
  Vector targets;
  Vector start;
  Vector solution;
  int fun_calls = 0;

  EntropyFixture()
    : features(5, 3), targets(3), start(Vector::Zero(3)), solution(3) {
    features << 1.0, 1.0, 1.0,
      1.0, 1.0, 0.0,
      1.0, 0.0, 1.0,
      1.0, 0.0, 0.0,
      1.0, 0.0, 0.0;
    targets << 1.0, 0.3, 0.5;
    solution << 0.0, -0.524869316, 0.487525860;
  }

  double Function(const Vector& x) {
    ++fun_calls;
    const Vector log_pdot = features * x;
    const double max_log = log_pdot.maxCoeff();
    const double sum_exp = (log_pdot.array() - max_log).exp().sum();
    const double log_z = max_log + std::log(sum_exp);
    return log_z - targets.dot(x);
  }

  Vector Gradient(const Vector& x) {
    const Vector log_pdot = features * x;
    const double max_log = log_pdot.maxCoeff();
    const double sum_exp = (log_pdot.array() - max_log).exp().sum();
    const double log_z = max_log + std::log(sum_exp);
    const Vector probabilities = (log_pdot.array() - log_z).exp().matrix();
    return features.transpose() * probabilities - targets;
  }
};

void ExpectStrongWolfe(const Vector& x,
                       const Vector& p,
                       double alpha,
                       const Objective& f,
                       const Gradient& grad,
                       double c1 = 1e-4,
                       double c2 = 0.9) {
  const double phi0 = f(x);
  const double phi_alpha = f(x + alpha * p);
  const double derphi0 = grad(x).dot(p);
  const double derphi_alpha = grad(x + alpha * p).dot(p);
  const double scale = std::max(1.0, std::abs(phi0));

  EXPECT_LE(phi_alpha, phi0 + c1 * alpha * derphi0 + 1e-12 * scale);
  EXPECT_LE(std::abs(derphi_alpha), std::abs(c2 * derphi0) + 1e-12 * scale);
}

TEST(CachedFGTest, KeepsOnlyLastEvaluation) {
  int calls = 0;
  auto fg = [&calls](const Vector& x, double& value, Vector& grad) {
    ++calls;
    value = x.squaredNorm();
    grad = 2.0 * x;
  };
  bfgs::CachedFG cfg{fg};

  Vector x(2);
  x << 1.0, 2.0;
  Vector y(2);
  y << 3.0, 4.0;

  double value = 0.0;
  Vector grad;

  cfg(x, value, grad);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(cfg.nfev(), 1);
  EXPECT_EQ(cfg.size(), 1);
  EXPECT_NEAR(value, 5.0, 0.0);
  ExpectVectorNear(grad, 2.0 * x, 0.0);

  cfg(x, value, grad);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(cfg.nfev(), 1);

  cfg(y, value, grad);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(cfg.nfev(), 2);
  EXPECT_EQ(cfg.size(), 1);

  cfg(x, value, grad);
  EXPECT_EQ(calls, 3);
  EXPECT_EQ(cfg.nfev(), 3);

  cfg.clear();
  EXPECT_EQ(cfg.size(), 0);
}


// Test case github.com/scipy/scipy
// scipy/scipy/optimize/tests/test_optimize.py
// Base test case for a simple constrained entropy maximization problem
// (the machine translation example of Berger et al in
// Computational Linguistics, vol 22, num 1, pp 39--72, 1996.)
TEST(BfgsMinimizeTest, EntropyMaximization) {
  EntropyFixture fixture;
  Objective objective = [&fixture](const Vector& x) { return fixture.Function(x); };
  Gradient gradient = [&fixture](const Vector& x) { return fixture.Gradient(x); };
  FG fg = [&](const Vector& x, double& value, Vector& grad) {
    value = objective(x);
    grad = gradient(x);
  };

  bfgs::BfgsOptions options = {.maxiter_bfgs = 1000, .gtol = 1e-7};

  const bfgs::BfgsResult result = bfgs::bfgs(fg, fixture.start, options);

  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::Success);
  EXPECT_EQ(result.success, true);
  EXPECT_LT(result.jac.lpNorm<Eigen::Infinity>(), options.gtol);
  EXPECT_NEAR(result.fun, fixture.Function(fixture.solution), 1e-6);
  EXPECT_NEAR(result.x[1], fixture.solution[1], 5e-6);
  EXPECT_NEAR(result.x[2], fixture.solution[2], 5e-6);
  EXPECT_EQ(result.nfev, 10);
  EXPECT_EQ(static_cast<std::size_t>(fixture.fun_calls), result.nfev + 1u);
  ExpectMatrixSymmetric(result.hess_inv, 1e-10);
}

TEST(BfgsMinimizeTest, Rosenbrock) {
  const bfgs::BfgsResult result = bfgs::bfgs(rosenbrock, RosenbrockStart());

  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::Success);
  EXPECT_EQ(result.success, true);
  EXPECT_LT(result.fun, 1e-12);
  EXPECT_LT(result.jac.lpNorm<Eigen::Infinity>(), 1e-5);
  ExpectVectorNear(result.x, Vector::Ones(5), 1e-4);
  EXPECT_LE(result.nit, 25);
  EXPECT_LE(result.nfev, 30);
  ExpectMatrixSymmetric(result.hess_inv, 1e-10);
}

TEST(BfgsMinimizeTest, Zakharov) {

  const bfgs::BfgsResult result = bfgs::bfgs(zakharov, ZakharovStart());

  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::Success);
  EXPECT_EQ(result.success, true);
  EXPECT_LT(result.fun, 1e-10);
  EXPECT_LT(result.jac.lpNorm<Eigen::Infinity>(), 1e-5);
  EXPECT_LE(result.nit, 6);
  EXPECT_LE(result.nfev, 8);
  ExpectVectorNear(result.x, Vector::Zero(5), 1e-4);
  ExpectMatrixSymmetric(result.hess_inv, 1e-10);
}

TEST(BfgsMinimizeTest, IterationLimit) {
  bfgs::BfgsOptions options = {.maxiter_bfgs = 0};

  const bfgs::BfgsResult result = bfgs::bfgs(rosenbrock,
                                       RosenbrockStart(),
                                       options);

  EXPECT_NE(result.status, bfgs::ConvergenceStatus::Success);
  EXPECT_EQ(result.success, false);
  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::MaxEval);
}

TEST(BfgsMinimizeTest, InvalidHessian) {
  const Vector x0 =  RosenbrockStart();

  bfgs::BfgsOptions negative;
  negative.hess_inv0 = -Matrix::Identity(5, 5);
  EXPECT_THROW(bfgs::bfgs(rosenbrock,
                          x0,
                          negative),
               std::invalid_argument);

  bfgs::BfgsOptions semipositive;
  Matrix semipositive_matrix = Matrix::Identity(5, 5);
  semipositive_matrix(0, 0) = 0.0;
  semipositive.hess_inv0 = semipositive_matrix;
  EXPECT_THROW(bfgs::bfgs(rosenbrock,
                          x0,
                          semipositive),
               std::invalid_argument);

  bfgs::BfgsOptions nonsymmetric;
  Matrix nonsymmetric_matrix = Matrix::Identity(5, 5);
  nonsymmetric_matrix(0, 1) = 0.25;
  nonsymmetric.hess_inv0 = nonsymmetric_matrix;
  EXPECT_THROW(bfgs::bfgs(rosenbrock,
                          x0,
                          nonsymmetric),
               std::invalid_argument);

  bfgs::BfgsOptions wrong_shape;
  wrong_shape.hess_inv0 = Matrix::Identity(4, 4);
  EXPECT_THROW(bfgs::bfgs(rosenbrock,
                          x0,
                          wrong_shape),
               std::invalid_argument);
}

TEST(BfgsMinimizeTest, InitialInverseHessianSanityMatchesDefaultSolutionQuality) {
  const Vector x0 = RosenbrockStart();

  bfgs::BfgsOptions baseline_options = {.gtol = 1e-8, .maxiter_bfgs = 1000};
  bfgs::BfgsOptions scaled_options = baseline_options;
  scaled_options.hess_inv0 = 1e-2 * Matrix::Identity(5, 5);

  const bfgs::BfgsResult baseline = bfgs::bfgs(rosenbrock, x0,
                                         baseline_options);
  const bfgs::BfgsResult scaled = bfgs::bfgs(rosenbrock, x0,
                                       scaled_options);

  EXPECT_NEAR(scaled.fun, baseline.fun, 1e-8);
  EXPECT_LT(scaled.fun, 1e-10);
  ExpectVectorNear(scaled.x, Vector::Ones(5), 1e-4);
}

TEST(BfgsMinimizeTest, XrtolTerminates) {
  const Vector x0 = RosenbrockStart();

  bfgs::BfgsOptions tight_options = {.gtol = 1e-10, .maxiter_bfgs = 1000};
  bfgs::BfgsOptions xrtol_options = tight_options;
  xrtol_options.xrtol = 1e-3;

  const bfgs::BfgsResult tight = bfgs::bfgs(rosenbrock,
                                      x0,
                                      tight_options);
  const bfgs::BfgsResult xrtol = bfgs::bfgs(rosenbrock,
                                      x0,
                                      xrtol_options);

  EXPECT_LT(xrtol.nit, tight.nit);
  EXPECT_GT(xrtol.jac.lpNorm<Eigen::Infinity>(), xrtol_options.gtol);
}

TEST(BfgsMinimizeTest, WolfeParametersValidandFunction) {
  const Vector x0 = RosenbrockStart();

  bfgs::BfgsOptions default_c2 = {.gtol = 1e-8, .maxiter_bfgs = 1000};
  bfgs::BfgsOptions small_c2 = default_c2;
  small_c2.c2 = 0.1;

  const bfgs::BfgsResult default_result = bfgs::bfgs(rosenbrock,
                                               x0,
                                               default_c2);
  const bfgs::BfgsResult small_c2_result = bfgs::bfgs(rosenbrock,
                                                x0,
                                                small_c2);

  EXPECT_LT(default_result.fun, 1e-10);
  EXPECT_LT(small_c2_result.fun, 1e-10);
  EXPECT_NE(default_result.nit, small_c2_result.nit);
}

class InvalidWolfeConstantsTest : public ::testing::TestWithParam<std::pair<double, double>> {};

TEST_P(InvalidWolfeConstantsTest, BfgsRejectsInvalidC1C2) {
  const auto [c1, c2] = GetParam();
  bfgs::BfgsOptions options;
  options.c1 = c1;
  options.c2 = c2;

  EXPECT_THROW(bfgs::bfgs(rosenbrock, RosenbrockStart(), options),
               std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(
                         BfgsMinimizeTest,
                         InvalidWolfeConstantsTest,
                         ::testing::Values(std::make_pair(0.5, 2.0),
                                           std::make_pair(-0.1, 0.1),
                                           std::make_pair(0.2, 0.1),
                                           std::make_pair(0.0, 0.9),
                                           std::make_pair(1e-4, 1.0)));

TEST(LineSearchTest, Wolfe1SatisfiesStrongWolfeOnQuadratic) {
  Matrix A(2, 2);
  A << 3.0, 0.5,
    0.5, 2.0;
  Objective f = [A](const Vector& x) { return x.dot(A * x) + 1.0; };
  Gradient grad = [A](const Vector& x) { return (A + A.transpose()) * x; };
  FG fg = [&, A](const Vector& x, double& value, Vector& gradient) {
    value = f(x);
    gradient = grad(x);
  };
  bfgs::CachedFG cfg{fg};

  Vector x(2);
  x << 1.0, -2.0;
  const Vector p = -grad(x);
  const double f0 = f(x);
  const Vector g0 = grad(x);

  bfgs::BfgsOptions options = {.amax = 512};
  const bfgs::LineSearchResult result = bfgs::line_search_wolfe1(cfg,
                                                           x, p, g0, f0, f0 + g0.norm() * 0.5, options);

  ASSERT_TRUE(result.alpha.has_value());
  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::Success);
  EXPECT_NEAR(result.phi_star, f(x + *result.alpha * p), 1e-12);
  ExpectStrongWolfe(x, p, *result.alpha, f, grad, options.c1, options.c2);
}

TEST(LineSearchTest, Wolfe2SatisfiesStrongWolfeOnQuadratic) {
  Matrix A(2, 2);
  A << 3.0, 0.5,
    0.5, 2.0;
  Objective f = [A](const Vector& x) { return x.dot(A * x) + 1.0; };
  Gradient grad = [A](const Vector& x) { return (A + A.transpose()) * x; };
  FG fg = [&, A](const Vector& x, double& value, Vector& gradient) {
    value = f(x);
    gradient = grad(x);
  };
  bfgs::CachedFG cfg{fg};

  Vector x(2);
  x << 1.0, -2.0;
  const Vector p = -grad(x);
  const double f0 = f(x);
  const Vector g0 = grad(x);

  bfgs::BfgsOptions options = {.amax = 512};
  const bfgs::LineSearchResult result = bfgs::line_search_wolfe2(cfg,
                                                           x, p, g0, f0, f0 + g0.norm() * 0.5, options);

  ASSERT_TRUE(result.alpha.has_value());
  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::Success);
  EXPECT_NEAR(result.phi_star, f(x + *result.alpha * p), 1e-12);
  ExpectStrongWolfe(x, p, *result.alpha, f, grad, options.c1, options.c2);
}

TEST(LineSearchTest, Wolfe2AcceptsBoundaryStepAtAmax) {
  Objective f = [](const Vector& x) { return x.dot(x); };
  Gradient grad = [](const Vector& x) { return 2.0 * x; };
  FG fg = [&](const Vector& x, double& value, Vector& gradient) {
    value = f(x);
    gradient = grad(x);
  };
  bfgs::CachedFG cfg{fg};

  Vector p(2);
  p << 1.0, 0.0;
  const Vector x = -60.0 * p;

  bfgs::BfgsOptions options = {.c2 = 0.5, .amax = 30};
  const double f0 = f(x);
  const Vector g0 = grad(x);
  const bfgs::LineSearchResult result = bfgs::line_search_wolfe2(cfg, x, p, g0, f0, f0 + g0.norm() * 0.5, options);

  ASSERT_TRUE(result.alpha.has_value());
  EXPECT_NEAR(*result.alpha, 30.0, 1e-12);
  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::Success);
  ExpectStrongWolfe(x, p, *result.alpha, f, grad, options.c1, options.c2);
}

TEST(LineSearchTest, Wolfe2ReturnsNulloptWhenAmaxPrecludesWolfeStep) {
  Objective f = [](const Vector& x) { return x.dot(x); };
  Gradient grad = [](const Vector& x) { return 2.0 * x; };
  FG fg = [&](const Vector& x, double& value, Vector& gradient) {
    value = f(x);
    gradient = grad(x);
  };
  bfgs::CachedFG cfg{fg};

  Vector p(2);
  p << 1.0, 0.0;
  const Vector x = -60.0 * p;

  bfgs::BfgsOptions options = {.c2 = 0.5, .amax = 29};
  const double f0 = f(x);
  const Vector g0 = grad(x);
  const bfgs::LineSearchResult result = bfgs::line_search_wolfe2(cfg, x, p, g0, f0, f0 + g0.norm() * 0.5, options);

  EXPECT_FALSE(result.alpha.has_value());
  EXPECT_EQ(result.status, bfgs::ConvergenceStatus::Error);
}

TEST(LineSearchTest, Wolfe1CurvatureParameterChangeStepLength) {
  Objective f = [](const Vector& x) {
    const double s = x[0];
    return -s + 0.05 * s * s;
  };
  Gradient grad = [](const Vector& x) {
    Vector g(1);
    g[0] = -1.0 + 0.1 * x[0];
    return g;
  };
  FG fg = [&](const Vector& x, double& value, Vector& gradient) {
    value = f(x);
    gradient = grad(x);
  };
  bfgs::CachedFG cfg{fg};

  Vector x(1);
  x << 0.0;
  Vector p(1);
  p << 1.0;

  bfgs::BfgsOptions loose = {};
  bfgs::BfgsOptions strict = {.c2 = 0.1};

  const double f0 = f(x);
  const Vector g0 = grad(x);
  const bfgs::LineSearchResult loose_result = bfgs::line_search_wolfe1(cfg, x, p, g0, f0, f0 + g0.norm() * 0.5, loose);
  const bfgs::LineSearchResult strict_result = bfgs::line_search_wolfe1(cfg, x, p, g0, f0, f0 + g0.norm() * 0.5, strict);

  ASSERT_TRUE(loose_result.alpha.has_value());
  ASSERT_TRUE(strict_result.alpha.has_value());
  EXPECT_NE(*loose_result.alpha, *strict_result.alpha);
  ExpectStrongWolfe(x, p, *loose_result.alpha, f, grad, loose.c1, loose.c2);
  ExpectStrongWolfe(x, p, *strict_result.alpha, f, grad, strict.c1, strict.c2);
}

TEST(LineSearchTest, Wolfe2CurvatureParameterChangeStepLength) {
  Objective f = [](const Vector& x) {
    const double s = x[0];
    return -s + 0.05 * s * s;
  };
  Gradient grad = [](const Vector& x) {
    Vector g(1);
    g[0] = -1.0 + 0.1 * x[0];
    return g;
  };
  FG fg = [&](const Vector& x, double& value, Vector& gradient) {
    value = f(x);
    gradient = grad(x);
  };
  bfgs::CachedFG cfg{fg};

  Vector x(1);
  x << 0.0;
  Vector p(1);
  p << 1.0;

  bfgs::BfgsOptions loose = {};
  bfgs::BfgsOptions strict = {.c2 = 0.1};

  const double f0 = f(x);
  const Vector g0 = grad(x);
  const bfgs::LineSearchResult loose_result = bfgs::line_search_wolfe2(cfg, x, p, g0, f0, f0 + g0.norm() * 0.5, loose);
  const bfgs::LineSearchResult strict_result = bfgs::line_search_wolfe2(cfg, x, p, g0, f0, f0 + g0.norm() * 0.5, strict);

  ASSERT_TRUE(loose_result.alpha.has_value());
  ASSERT_TRUE(strict_result.alpha.has_value());
  EXPECT_NE(*loose_result.alpha, *strict_result.alpha);
  ExpectStrongWolfe(x, p, *loose_result.alpha, f, grad, loose.c1, loose.c2);
  ExpectStrongWolfe(x, p, *strict_result.alpha, f, grad, strict.c1, strict.c2);
}

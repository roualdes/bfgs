#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;

namespace bfgs {

/**
 * @brief Options passed to BFGS and subsequent line searches.
 */
struct BfgsOptions {
  double gtol = 1e-5;
  double xrtol = 1e-14;
  double c1 = 1e-4;
  double c2 = 0.9;
  // hess_inv0 otherwise identity
  std::optional<Matrix> hess_inv0 = std::nullopt;
  double amin = 1e-100;
  // amax otherwise ignored
  std::optional<double> amax = std::nullopt;
  // maxiter_bfgs otherwise chosen at runtime
  std::optional<std::size_t> maxiter_bfgs = std::nullopt;
  std::size_t maxiter_wolfe1 = 100;
  std::size_t maxiter_wolfe2 = 10;
  std::size_t maxiter_zoom = 10;
};

/**
 * @brief Convergence status for line search and BFGS output.
 */
enum class ConvergenceStatus { Success, Warning, Error, MaxEval };

/**
 * @brief Stores result of BFGS.
 */
struct BfgsResult {
  Vector x;
  double fun = std::numeric_limits<double>::quiet_NaN();
  Vector jac;
  Matrix hess_inv;
  std::size_t nfev = 0;
  std::size_t nit = 0;
  ConvergenceStatus status = ConvergenceStatus::Warning;
  bool success = false;
  std::string message;
};

/**
 * @brief Stores result of a line search.
 */
struct LineSearchResult {
  std::optional<double> alpha;
  double phi_star = std::numeric_limits<double>::quiet_NaN();
  double phi0 = std::numeric_limits<double>::quiet_NaN();
  std::size_t iterations = 0;
  ConvergenceStatus status = ConvergenceStatus::Warning;
  std::string message;
};

inline bool has_usable_step(const LineSearchResult& ls) noexcept {
  return ls.alpha.has_value() &&
         std::isfinite(*ls.alpha) &&
         *ls.alpha > 0.0 &&
         std::isfinite(ls.phi_star);
}

/**
 * @brief Return the bits associated with input.
 *
 * @param[in] x A double from which to obtain bits.
 *
 * @return Bits associated with input.
 */
inline std::uint64_t double_bits(double x) noexcept {
  std::uint64_t bits;
  std::memcpy(&bits, &x, sizeof(double));
  return bits;
}

/**
 * @brief Compare two Eigen::VectorXd values by bit pattern.
 *
 * @param[in] a First vector
 * @param[in] b Second vector
 *
 * @return A boolean value, true if the vectors are exactly equal.
 */
struct VectorEqual {
  bool operator()(const Vector& a, const Vector& b) const noexcept {
    if (a.size() != b.size()) {
      return false;
    }
    for (Eigen::Index i = 0; i < a.size(); ++i) {
      if (double_bits(a[i]) != double_bits(b[i])) {
        return false;
      }
    }
    return true;
  }
};

/**
 * @brief A class that caches a function and gradient evaluation based
 * on the input point.
 *
 * The cached function should accept an `Eigen::VectorXd`, a `double&`,
 * and an `Eigen::VectorXd&`, writing the function value and gradient
 * to the output parameters. When the input vector matches the cached point,
 * the cached value will be returned without re-evaluating the function.
 */
template <typename Function>
class CachedFG {
public:
  struct Result {
    double value = std::numeric_limits<double>::quiet_NaN();
    Vector grad;
  };

  CachedFG() = default;

  /**
   * @brief Constructor accepting the function to be cached.
   * @param[in] f Function to be cached, which accepts an
   * `Eigen::VectorXd`, a `double&`, and an `Eigen::VectorXd&`.
   */
  explicit CachedFG(Function& f)
    : f_(&f), nfev_(0) {}

  /**
   * @brief Enables the cached function to be evaluated as a
   * boolean expression.
   */
  explicit operator bool() const noexcept {
    return f_ != nullptr;
  }

  /**
   * @brief Evaluate cached function if input has not previously been
   * seen, otherwise return cached value.
   *
   * @param[in] x Argument of function.
   * @param[out] value Function value at argument.
   * @param[out] grad Function gradient at argument.
   */
  void operator()(const Vector& x, double& value, Vector& grad) {
    if (!f_) {
      throw std::bad_function_call{};
    }

    if (cached_x_.has_value() && VectorEqual{}(*cached_x_, x)) {
      value = cached_result_.value;
      grad = cached_result_.grad;
      return;
    }

    (*f_)(x, value, grad);
    cached_x_ = x;
    cached_result_ = Result{value, grad};
    ++nfev_;
  }

  /**
   * @brief Clear cache.
   */
  void clear() {
    cached_x_.reset();
    cached_result_ = Result{};
  }

  /**
   * @brief Size of cache.
   *
   * @return Size of cache as `size_t`.
   */
  std::size_t size() const {
    return cached_x_.has_value() ? 1U : 0U;
  }

  /**
   * @brief Number of non-cached function calls.
   *
   * @return Non-cached function calls.
   */
  std::size_t nfev() {
    return nfev_;
  }

private:
  Function* f_ = nullptr;
  std::size_t nfev_ = 0;
  std::optional<Vector> cached_x_;
  Result cached_result_;
};

/**
 * @brief Ensure line search options @p c1 and @p c2 are valid,
 * otherwise throw.
 */
inline void check_c1_c2(double c1, double c2) {
  if (!(c1 > 0.0 && c1 < c2 && c2 < 1.0)) {
    throw std::invalid_argument("line search requires 0 < c1 < c2 < 1");
  }
}

/**
 * @brief Check if two doubles are close.
 *
 * This is an implementation of the Numpy function of the same name,
 * as such this function is not symmetric in the first two arguments.
 *
 * @param[in] a First double.
 * @param[in] b Second double.
 * @param[in] rtol Relative tolerance, defaults to 1e-5.
 * @param[in] atol Absolute tolerance, defaults to 1e-8.
 *
 * @return A boolean value, `true` if the doubles are close.
 */
inline bool isclose(const double a, const double b,
                    const double rtol = 1e-5,
                    const double atol = 1e-8) {
  return std::abs(a - b) <= (atol + rtol * std::abs(b));
}

/**
 * @brief Check if two `Eigen::VectorXd`s are close.
 *
 * Repeatedly calls `isclose` on pairwise elements of the first two
 * arguments.  If first two arguments are not the same size,
 * immediately returns false.
 *
 * @param[in] a First Eigen::VectorXd.
 * @param[in] b Second Eigen::VectorXd.
 * @param[in] rtol Relative tolerance, defaults to 1e-5.
 * @param[in] atol Absolute tolerance, defaults to 1e-8.
 * @return A boolean value, `true` if the vectors are close.
 */
inline bool same_point(const Vector &a, const Vector &b,
                       const double rtol = 1e-05,
                       const double atol = 1e-08) {
  if (a.size() != b.size()) {
    return false;
  }
  for (Eigen::Index i = 0; i < a.size(); ++i) {
    if (!isclose(a[i], b[i], rtol, atol)) {
      return false;
    }
  }
  return true;
}

/**
 * @brief Check an initial inverse Hessian matrix.
 *
 * Ensure matrix is appropriately sized, square, contains only finite
 * numbers, and is symmetric. Throws if anything incorrect.
 *
 * @param[in] h An Eigen::MatrixXd
 * @param[in] n Size of each dimension of matrix.
 */
inline void check_hess_inv0(const Matrix &h, Eigen::Index n) {
  if (h.rows() != n || h.cols() != n) {
    throw std::invalid_argument("hess_inv0 must have shape n by n");
  }
  if (!h.array().isFinite().all()) {
    throw std::invalid_argument("hess_inv0 must contain only finite values");
  }
  const Matrix sym = 0.5 * (h + h.transpose());
  if (!h.isApprox(h.transpose(), 1e-12)) {
    throw std::invalid_argument(
                                "hess_inv0 must be symmetric positive definite");
  }
  Eigen::LLT<Matrix> llt(sym);
  if (llt.info() != Eigen::Success) {
    throw std::invalid_argument(
                                "hess_inv0 must be symmetric positive definite");
  }
}

/**
 * @brief Finds minimizer of a cubic polynomial.
 *
 * Finds the minimizer of a cubic polynomial that goes through the
 * points `(a, fa)`, `(b, fb)`, and `(c, fc)` with derivative at @p a
 * of @p fpa. If no minimizer is found return `std::nullopt`.
 *
 * see github.com/scipy/scipy
 * scipy/scipy/optimize/_linesearch.py::_cubicmin
 *
 * @param[in] a Point on x-axis
 * @param[in] fa Value of function at a
 * @param[in] fpa Deriative of function at a
 * @param[in] b Point on x-axis
 * @param[in] fb Value of function at b
 * @param[in] c Point on x-axis
 * @param[in] fc Value of function at c
 *
 * @return minimzer of cubic polynomial or std::nullopt if no
 * minimizer found
 */
inline std::optional<double> cubic_min(double a, double fa, double fpa,
                                       double b, double fb, double c,
                                       double fc) {
  const double C = fpa;
  const double db = b - a;
  const double dc = c - a;
  const double denom = (db * dc) * (db * dc) * (db - dc);

  if (denom == 0.0 || !std::isfinite(denom)) {
    return std::nullopt;
  }

  const double rhs1 = fb - fa - C * db;
  const double rhs2 = fc - fa - C * dc;
  const double A = (dc * dc * rhs1 - db * db * rhs2) / denom;
  const double B = (-dc * dc * dc * rhs1 + db * db * db * rhs2) / denom;
  const double radical = B * B - 3.0 * A * C;

  if (A == 0.0 || radical < 0.0 || !std::isfinite(radical)) {
    return std::nullopt;
  }

  const double xmin = a + (-B + std::sqrt(radical)) / (3.0 * A);
  if (!std::isfinite(xmin)) {
    return std::nullopt;
  }
  return xmin;
}

/**
 * @brief Finds minimizer of a quadratic polynomial.
 *
 * Finds the minimizer of a quadratic polynomial that goes through the
 * points `(a, fa)` and `(b, fb)` with derivative @p fpa at @p a. If no
 * minimizer is found return `std::nullopt`.
 *
 * see github.com/scipy/scipy
 * scipy/scipy/optimize/_linesearch.py::_quadmin
 *
 * @param[in] a Point on x-axis
 * @param[in] fa Value of function at a
 * @param[in] fpa Deriative of function at a
 * @param[in] b Point on x-axis
 * @param[in] fb Value of function at b
 *
 * @return minimizer of quadratic polynomial or std::nullopt if no
 * minimizer found
 */
inline std::optional<double> quad_min(double a, double fa, double fpa, double b,
                                      double fb) {
  const double db = b - a;
  if (db == 0.0 || !std::isfinite(db)) {
    return std::nullopt;
  }

  const double B = (fb - fa - fpa * db) / (db * db);
  if (B == 0.0 || !std::isfinite(B)) {
    return std::nullopt;
  }

  const double xmin = a - fpa / (2.0 * B);
  if (!std::isfinite(xmin)) {
    return std::nullopt;
  }
  return xmin;
}

/**
 * @brief Zoom stage of `line_search_wolfe2`.
 *
 * Implements Algorithm 3.6 (zoom) in Wright and Nocedal, 'Numerical
 * Optimization', 2006, p. 61.
 *
 * see github.com/scipy/scipy
 * scipy/scipy/optimize/_linesearch.py::_zoom
 */
template <typename PhiDPhi>
LineSearchResult zoom(double a_lo, double a_hi, double phi_lo, double phi_hi,
                      double derphi_lo,
                      PhiDPhi &phi_dphi,
                      double phi0,
                      double derphi0, double c1, double c2, std::size_t maxiter) {
  const double delta1 = 0.2;
  const double delta2 = 0.1;
  double phi_rec = phi0;
  double a_rec = 0.0;

  for (std::size_t i = 0; i <= maxiter; ++i) {
    const double dalpha = a_hi - a_lo;
    const double width = std::abs(dalpha);
    const double a = std::min(a_lo, a_hi);
    const double b = std::max(a_lo, a_hi);

    if (width <= std::numeric_limits<double>::epsilon() *
        std::max(1.0, std::max(std::abs(a_lo), std::abs(a_hi)))) {
      std::string msg = "bfgs::zoom: could not find a solution within a_hi - a_lo";
      return {std::nullopt, std::numeric_limits<double>::quiet_NaN(), phi0, i, ConvergenceStatus::Error, msg};
    }

    std::optional<double> a_j;
    if (i > 0) {
      const double cchk = delta1 * width;
      a_j = cubic_min(a_lo, phi_lo, derphi_lo, a_hi, phi_hi, a_rec, phi_rec);
      if (!a_j.has_value() || *a_j > b - cchk || *a_j < a + cchk) {
        a_j = std::nullopt;
      }
    }

    if (!a_j.has_value()) {
      const double qchk = delta2 * width;
      a_j = quad_min(a_lo, phi_lo, derphi_lo, a_hi, phi_hi);
      if (!a_j.has_value() || *a_j > b - qchk || *a_j < a + qchk) {
        a_j = a_lo + 0.5 * dalpha;
      }
    }

    const auto [phi_aj, derphi_aj] = phi_dphi(*a_j);
    if ((phi_aj > phi0 + c1 * (*a_j) * derphi0) || (phi_aj >= phi_lo)) {
      phi_rec = phi_hi;
      a_rec = a_hi;
      a_hi = *a_j;
      phi_hi = phi_aj;
    } else {
      if (std::abs(derphi_aj) <= -c2 * derphi0) {
        std::string msg = "bfgs::zoom: terminated successfully";
        return {*a_j, phi_aj, phi0, i, ConvergenceStatus::Success, msg};
      }

      if (derphi_aj * (a_hi - a_lo) >= 0.0) {
        phi_rec = phi_hi;
        a_rec = a_hi;
        a_hi = a_lo;
        phi_hi = phi_lo;
      } else {
        phi_rec = phi_lo;
        a_rec = a_lo;
      }
      a_lo = *a_j;
      phi_lo = phi_aj;
      derphi_lo = derphi_aj;
    }
  }

  std::string msg = "bfgs::zoom: maxiterations reached.";
  return {std::nullopt, std::numeric_limits<double>::quiet_NaN(), phi0, maxiter, ConvergenceStatus::Error, msg};
}

/**
 * @brief Initialize step size `a` for line search `phi(a) = f(x + a *
 * p)` in direction `p` from point `x`.
 *
 * @param[in] phi0 Value of phi at a = 0.
 * @param[in] old_phi0 Value of phi at previous `a`.
 * @param[in] derphi0 Value of `d_a phi(a)` at a = 0.
 *
 * @return A reasonable guess for the initial step size.
 */
double initial_alpha(const double phi0, const double old_phi0, const double derphi0) {
  double alpha1 = 1.0;
  if (derphi0 != 0.0) {
    alpha1 = std::min(1.0, 1.01 * 2.0 * (phi0 - old_phi0) / derphi0);
    if (alpha1 < 0.0 || !std::isfinite(alpha1)) {
      alpha1 = 1.0;
    }
  }
  return alpha1;
}

/**
 * @brief Find step size using Nocedal-Wright line search method.
 *
 * Implements Algorithm 3.5 (line search algorithm) in Wright and
 * Nocedal, 'Numerical Optimization', 2006, p.60.
 *
 * Find step size using Nocedal-Write line search method that
 * satisfies strong Wolfe conditions.
 *
 * see github.com/scipy/scipy
 * scipy/scipy/optimize/_linesearch.py::line_search_wolfe2
 *
 * @param[in] fg Cached function to minimize along direction `pk`
 * @param[in] xk Point at which to minimze `fg` along `pk`
 * @param[in] pk Search direction along which to minimize `fg`
 * @param[in] gfk Gradient of `fg` at `xk`
 * @param[in] old_fval Function value for `fg` at `xk`
 * @param[in] old_old_fval Function value for `fg` at point preceeding `xk`
 * @param[in] options BFGS options
 *
 * @return LineSearchResult object
 */
template <typename CachedFunction>
LineSearchResult line_search_wolfe2(CachedFunction& fg,
                                    const Vector& xk,
                                    const Vector& pk,
                                    const Vector& gfk,
                                    const double old_fval,
                                    const double old_old_fval,
                                    const BfgsOptions &options) {

  if (xk.size() != pk.size()) {
    throw std::invalid_argument("line_search_wolfe2: xk and pk must have the same size");
  }

  Vector x_eval(xk.size());
  Vector grad_eval(xk.size());
  auto phi_dphi = [&](double alpha) -> std::pair<double, double> {
    double value = std::numeric_limits<double>::quiet_NaN();
    x_eval.noalias() = xk + alpha * pk;
    fg(x_eval, value, grad_eval);
    return std::make_pair(value, grad_eval.dot(pk));
  };

  const double phi0 = old_fval;
  const double old_phi0 = old_old_fval;
  const double derphi0 = gfk.dot(pk);
  double alpha0 = 0.0;
  double alpha1 = initial_alpha(phi0, old_phi0, derphi0);

  if (options.amax.has_value()) {
    alpha1 = std::min(alpha1, *options.amax);
  }

  double phi_a0 = phi0;
  double derphi_a0 = derphi0;
  auto [phi_a1, derphi_a1] = phi_dphi(alpha1);

  for (std::size_t i = 0; i < options.maxiter_wolfe2; ++i) {
    if (alpha1 == 0.0 || (options.amax.has_value() && alpha0 > *options.amax)) {
      std::string msg = "bfgs::scalar_search_wolfe2: could not find a solution <= amax";
      return {std::nullopt, phi0, phi0, i, ConvergenceStatus::Error, msg};
    }

    const bool not_first_iteration = i > 0;
    if ((phi_a1 > phi0 + options.c1 * alpha1 * derphi0) ||
        (not_first_iteration && phi_a1 >= phi_a0)) {
      return zoom(alpha0, alpha1, phi_a0, phi_a1, derphi_a0,
                  phi_dphi,
                  phi0,
                  derphi0, options.c1, options.c2, options.maxiter_zoom);
    }

    std::tie(std::ignore, derphi_a1) = phi_dphi(alpha1);
    if (std::abs(derphi_a1) <= -options.c2 * derphi0) {
      std::string msg = "bfgs::scalar_search_wolfe2: terminated successfully.";
      return {alpha1, phi_a1, phi0, i, ConvergenceStatus::Success, msg};
    }

    if (derphi_a1 >= 0.0) {
      return zoom(alpha1, alpha0, phi_a1, phi_a0, derphi_a1,
                  phi_dphi,
                  phi0,
                  derphi0, options.c1, options.c2, options.maxiter_zoom);
    }

    double alpha2 = 2.0 * alpha1;
    if (options.amax.has_value()) {
      alpha2 = std::min(alpha2, *options.amax);
    }

    alpha0 = alpha1;
    alpha1 = alpha2;
    phi_a0 = phi_a1;
    derphi_a0 = derphi_a1;
    std::tie(phi_a1, std::ignore) = phi_dphi(alpha1);
  }

  std::string msg = "bfgs::scalar_search_wolfe2: max iterations reached";
  return {alpha1, phi_a1, phi0, options.maxiter_wolfe2, ConvergenceStatus::MaxEval, msg};
}

/**
 * @brief Moré-Thuente DCSTEP line search enforcing (strong) Wolfe conditions.
 *
 * A C++ implementation of the MINPACK-2 DCSTEP subroutine from
 * https://ftp.mcs.anl.gov/pub/MINPACK-2/csrch/dcstep.f
 *
 * @cite J. J. Moré and D. J. Thuente, "Line Search Algorithms with
 * Guaranteed Sufficient Decrease", ACM Trans. Math. Softw.,
 * 20(3), 1994, pp. 286–307.
 *
 * This product includes software developed by the University of Chicago,
 * as Operator of Argonne National Laboratory.
 *
 * See LICENSE-MINPACK in source folder of this library.
 */
void dcstep(double &stx, double &fx, double &dx,
            double &sty, double &fy, double &dy,
            double &stp, const double fp, const double dp,
            bool &brackt, const double stpmin, const double stpmax) {

  // sign(dp)*sign(dx)
  const double sgnd = dp * (dx >= 0.0 ? 1.0 : -1.0);

  double stpf = stp; // proposed next step

  if (fp > fx) {
    // Case 1: higher function value -> minimizer bracketed between stx and stp
    const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
    const double s = std::max({std::abs(theta), std::abs(dx), std::abs(dp)});
    double gamma = s * std::sqrt((theta/s)*(theta/s) - (dx/s)*(dp/s));
    if (stp < stx) gamma = -gamma;
    const double p = (gamma - dx) + theta;
    const double q = ((gamma - dx) + gamma) + dp;
    const double r = p / q;
    const double stpc = stx + r * (stp - stx);                                  // cubic
    const double stpq = stx + (dx / (((fx - fp)/(stp - stx)) + dx) / 2.0) * (stp - stx); // quadratic
    stpf = (std::abs(stpc - stx) < std::abs(stpq - stx)) ? stpc : (stpc + (stpq - stpc)/2.0);
    brackt = true;
  } else if (sgnd < 0.0) {
    // Case 2: lower f and opposite derivative signs -> bracketed between stx and stp
    const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
    const double s = std::max({std::abs(theta), std::abs(dx), std::abs(dp)});
    double gamma = s * std::sqrt((theta/s)*(theta/s) - (dx/s)*(dp/s));
    if (stp > stx) gamma = -gamma;
    const double p = (gamma - dp) + theta;
    const double q = ((gamma - dp) + gamma) + dx;
    const double r = p / q;
    const double stpc = stp + r * (stx - stp);               // cubic
    const double stpq = stp + (dp/(dp - dx)) * (stx - stp);   // secant
    stpf = (std::abs(stpc - stp) > std::abs(stpq - stp)) ? stpc : stpq;
    brackt = true;
  } else if (std::abs(dp) < std::abs(dx)) {
    // Case 3: lower f, same derivative sign, |dp| decreases
    const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
    const double s = std::max({std::abs(theta), std::abs(dx), std::abs(dp)});
    const double rad = std::max(0.0, (theta/s)*(theta/s) - (dx/s)*(dp/s));
    double gamma = s * std::sqrt(rad);
    if (stp > stx) gamma = -gamma;
    const double p = (gamma - dp) + theta;
    const double q = (gamma + (dx - dp)) + gamma;
    const double r = p / q;
    double stpc;
    if (r < 0.0 && gamma != 0.0) {
      stpc = stp + r * (stx - stp); // cubic
    } else {
      stpc = (stp > stx) ? stpmax : stpmin; // bound
    }
    const double stpq = stp + (dp/(dp - dx)) * (stx - stp); // secant
    if (brackt) {
      stpf = (std::abs(stpc - stp) < std::abs(stpq - stp)) ? stpc : stpq;
      if (stp > stx) stpf = std::min(stp + 0.66 * (sty - stp), stpf);
      else            stpf = std::max(stp + 0.66 * (sty - stp), stpf);
    } else {
      stpf = (std::abs(stpc - stp) > std::abs(stpq - stp)) ? stpc : stpq;
      stpf = std::clamp(stpf, stpmin, stpmax);
    }
  } else {
    // Case 4: lower f, same derivative sign, |dp| does not decrease
    if (brackt) {
      const double theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
      const double s = std::max({std::abs(theta), std::abs(dy), std::abs(dp)});
      double gamma = s * std::sqrt((theta/s)*(theta/s) - (dy/s)*(dp/s));
      if (stp > sty) gamma = -gamma;
      const double p = (gamma - dp) + theta;
      const double q = ((gamma - dp) + gamma) + dy;
      const double r = p / q;
      const double stpc = stp + r * (sty - stp); // cubic toward sty
      stpf = stpc;
    } else {
      stpf = (stp > stx) ? stpmax : stpmin; // push to bound
    }
  }

  // Update interval endpoints to continue bracketing the minimizer
  if (fp > fx) {
    sty = stp;
    fy = fp;
    dy = dp;
  } else {
    if (sgnd < 0.0) {
      sty = stx;
      fy = fx;
      dy = dx;
    }
    stx = stp;
    fx = fp;
    dx = dp;
  }

  stp = stpf;
}

/**
 * @brief Find step size using Moré-Thuente line search method.
 *
 * Find step size using Moré-Thuente line search method that
 * satisfies strong Wolfe conditions.
 *
 * @cite J. J. Moré and D. J. Thuente, "Line Search Algorithms with
 * Guaranteed Sufficient Decrease", ACM Trans. Math. Softw.,
 * 20(3), 1994, pp. 286–307.
 *
 * see github.com/scipy/scipy
 * scipy/scipy/optimize/_linesearch.py::line_search_wolfe1
 *
 * @param[in] fg Cached function to minimize along direction `pk`
 * @param[in] xk Point at which to minimze `fg` along `pk`
 * @param[in] pk Search direction along which to minimize `fg`
 * @param[in] gfk Gradient of `fg` at `xk`
 * @param[in] old_fval Function value for `fg` at `xk`
 * @param[in] old_old_fval Function value for `fg` at point preceeding `xk`
 * @param[in] options BFGS options
 *
 * @return LineSearchResult object
 */
template <typename CachedFunction>
LineSearchResult line_search_wolfe1(CachedFunction& fg,
                                    const Vector& xk,
                                    const Vector& pk,
                                    const Vector& gfk,
                                    const double old_fval,
                                    const double old_old_fval,
                                    const BfgsOptions &options) {

  double stpmin = options.amin;
  double stpmax = options.amax.value_or(1e100);
  double ftol = options.c1;
  double gtol = options.c2;
  double xtol = options.xrtol;
  std::size_t maxfev = options.maxiter_wolfe1;

  if (xk.size() != pk.size()) {
    throw std::invalid_argument("line_search_wolfe2: xk and pk must have the same size");
  }

  Vector x_eval(xk.size());
  Vector grad_eval(xk.size());
  auto phi_dphi = [&](double alpha) -> std::pair<double, double> {
    double value = std::numeric_limits<double>::quiet_NaN();
    x_eval.noalias() = xk + alpha * pk;
    fg(x_eval, value, grad_eval);
    return std::make_pair(value, grad_eval.dot(pk));
  };

  double stp = 0.0;
  LineSearchResult R;
  R.alpha = stp;
  R.iterations = 0;

  if (stpmin < 0.0 || stpmax < stpmin) {
    R.status = ConvergenceStatus::Error;
    R.message = "line_search_wolfe1: invalid [stpmin, stpmax]";
    return R;
  }

  const double phi0 = old_fval;
  const double old_phi0 = old_old_fval;
  const double derphi0 = gfk.dot(pk);
  stp = initial_alpha(phi0, old_phi0, derphi0);

  const double finit = phi0;
  const double ginit = derphi0;

  bool   brackt = false;
  int    stage  = 1;
  double gtest  = ftol * ginit;
  double width  = stpmax - stpmin;
  double width1 = width / 0.5;

  double stx = 0.0;
  double fx = finit;
  double gx = ginit;
  double sty = 0.0;
  double fy = finit;
  double gy = ginit;
  double stmin = 0.0;
  double stmax = stp + 4.0 * stp;

  for (;;) {
    auto [f, g] = phi_dphi(stp);
    ++R.iterations;

    const double ftest = finit + stp * gtest;
    if (stage == 1 && f <= ftest && g >= 0.0) {
      stage = 2;
    }

    // Convergence (strong Wolfe)
    if (f <= ftest && std::abs(g) <= gtol * (-ginit)) {
      R.status = ConvergenceStatus::Success;
      R.message = "line_search_wolfe1: strong Wolfe conditions satisfied";
      R.alpha = stp;
      R.phi_star = f;
      R.phi0 = phi0;
      return R;
    }

    if (brackt && (stp <= stmin || stp >= stmax)) {
      R.status = ConvergenceStatus::Warning;
      R.message = "line_search_wolfe1: roundoff prevents making progress (trial step hit bracket bound)";
      R.alpha = stx;
      R.phi_star = fx;
      R.phi0 = phi0;
      return R;
    }
    if (brackt && (stmax - stmin) <= xtol * stmax) {
      R.status = ConvergenceStatus::Warning;
      R.message = "line_search_wolfe1: xtol satisfied (interval too small)";
      R.alpha = stx;
      R.phi_star = fx;
      R.phi0 = phi0;
      return R;
    }
    if (R.iterations >= maxfev) {
      R.status = ConvergenceStatus::MaxEval;
      R.message = "line_search_wolfe1: maximum evaluations reached";
      R.alpha = stx;
      R.phi_star = fx;
      R.phi0 = phi0;
      return R;
    }

    if (stage == 1 && f <= fx && f > ftest) {
      // Use modified function psi for choice of step
      double fm  = f  - stp * gtest;
      double fxm = fx - stx * gtest;
      double fym = fy - sty * gtest;
      double gm  = g  - gtest;
      double gxm = gx - gtest;
      double gym = gy - gtest;

      dcstep(stx, fxm, gxm, sty, fym, gym, stp, fm, gm, brackt, stmin, stmax);

      fx = fxm + stx * gtest;
      gx = gxm + gtest;
      fy = fym + sty * gtest;
      gy = gym + gtest;
    } else {
      dcstep(stx, fx, gx, sty, fy, gy, stp, f, g, brackt, stmin, stmax);
    }

    // Possibly do a bisection if progress stalls
    if (brackt) {
      if (std::abs(sty - stx) >= 0.66 * width1) {
        stp = stx + 0.5 * (sty - stx);
      }
      width1 = width;
      width  = std::abs(sty - stx);
    }

    // Update admissible interval for stp
    if (brackt) {
      stmin = std::min(stx, sty);
      stmax = std::max(stx, sty);
    } else {
      stmin = stp + 1.1 * (stp - stx);
      stmax = stp + 4.0 * (stp - stx);
    }

    // Force within user bounds
    stp = std::clamp(stp, stpmin, stpmax);

    // If progress impossible, return best so far
    if ((brackt && (stp <= stmin || stp >= stmax)) ||
        (brackt && (stmax - stmin) <= xtol * stmax)) {
      stp = stx;
    }
  }
}

/**
 * @brief Combined line search method
 *
 * Attempt Moré-Thuente line search first. If this fails, try
 * Nocedal-Wright line search.
 *
 * see github.com/scipy/scipy
 * scipy/scipy/optimize/_optimize.py::_line_search_wolfe12
 */
template <typename CachedFunction>
inline LineSearchResult line_search(CachedFunction& fg,
                                    const Vector& xk,
                                    const Vector& pk,
                                    const Vector& gfk,
                                    const double old_fval,
                                    const double old_old_fval,
                                    const BfgsOptions& options) {
  LineSearchResult ls1 = line_search_wolfe1(fg, xk, pk, gfk, old_fval, old_old_fval, options);
  if (has_usable_step(ls1)) {
    return ls1;
  }
  LineSearchResult ls2 = line_search_wolfe2(fg, xk, pk, gfk, old_fval, old_old_fval, options);
  return ls2;
}

/**
 * @brief Minimize function using BFGS.
 *
 * BFGS using a cached function which accepts an `Eigen::VectorXd`, a
 * `double&`, and an `Eigen::VectorXd&`, writing the function value and
 * gradient to the output parameters.
 *
 * @param[in] fg A function to be minimized and cached using CachedFG.
 * @param[in] x0 An initial value from which the function will be minimized.
 * @param[in] options An instance of `BfgsOptions` specifying the minimization routine parameters.
 *
 * @return A `BfgsResult` which contains information about the found, or inability to find, a minimum of the input function.
 */
template <typename CachedFunction>
BfgsResult minimize_bfgs(CachedFunction& fg, const Vector &x0,
                         const BfgsOptions &options) {
  if (!fg) {
    throw std::invalid_argument("objective function must be callable");
  }
  if (x0.size() == 0) {
    throw std::invalid_argument("x0 must contain at least one variable");
  }
  check_c1_c2(options.c1, options.c2);

  const Eigen::Index n = x0.size();
  const std::size_t maxiter =
    options.maxiter_bfgs.value_or(static_cast<std::size_t>(n) * 200U);

  Vector xk = x0;
  const Matrix I = Matrix::Identity(n, n);
  Matrix Hk = I;
  if (options.hess_inv0.has_value()) {
    check_hess_inv0(*options.hess_inv0, n);
    Hk = *options.hess_inv0;
  }

  double old_fval = std::numeric_limits<double>::quiet_NaN();
  Vector gfk;
  fg(xk, old_fval, gfk);
  double gnorm = gfk.lpNorm<Eigen::Infinity>();
  double old_old_fval = old_fval + gfk.norm() * 0.5;

  int warnflag = 0;
  std::size_t k = 0;

  while (gnorm > options.gtol && k < maxiter) {
    Vector pk = -(Hk * gfk);
    if (!pk.array().isFinite().all() || pk.squaredNorm() == 0.0) {
      warnflag = 2;
      break;
    }

    // A positive definite inverse Hessian should make this a descent
    // direction. If that property is lost, stop without discarding Hk so
    // callers can still inspect the curvature accumulated so far.
    if (gfk.dot(pk) >= 0.0) {
      warnflag = 2;
      break;
    }

    LineSearchResult ls = line_search(fg, xk, pk, gfk, old_fval, old_old_fval, options);
    if (!has_usable_step(ls)) {
      warnflag = 2;
      break;
    }

    const double alpha_k = *ls.alpha;
    const Vector sk = alpha_k * pk;
    const Vector xkp1 = xk + sk;

    const double previous_fval = old_fval;
    old_fval = ls.phi_star;
    old_old_fval = previous_fval;
    xk = xkp1;

    Vector gfkp1;
    fg(xkp1, old_fval, gfkp1);
    const Vector yk = gfkp1 - gfk;
    gfk = gfkp1;
    ++k;

    gnorm = gfk.lpNorm<Eigen::Infinity>();
    if (gnorm <= options.gtol) {
      break;
    }

    if (alpha_k * pk.norm() <= options.xrtol * (options.xrtol + xk.norm())) {
      break;
    }

    if (!std::isfinite(old_fval)) {
      warnflag = 2;
      break;
    }

    const double rhok_inv = yk.dot(sk);
    const double rhok = (rhok_inv == 0.0) ? 1000.0 : 1.0 / rhok_inv;
    if (!std::isfinite(rhok)) {
      warnflag = 2;
      break;
    }

    // Equivalent to (I - rho * s * y') H (I - rho * y * s') + rho * s * s',
    // but avoids forming the dense A1 and A2 matrices.
    const Vector Hyk = Hk * yk;
    const double yHy = yk.dot(Hyk);
    const double ss_coeff = rhok * (rhok * yHy + 1.0);
    Hk.noalias() += ss_coeff * sk * sk.transpose();
    Hk.noalias() -= rhok * Hyk * sk.transpose();
    Hk.noalias() -= rhok * sk * Hyk.transpose();
    Hk = (0.5 * (Hk + Hk.transpose())).eval();
  }

  const double fval = old_fval;
  ConvergenceStatus status;
  std::string msg;
  bool success = false;

  if (warnflag == 2) {
    status = ConvergenceStatus::Error;
    msg = "Desired error not necessarily achieved due to precision loss.";
  } else if (k >= maxiter && gnorm > options.gtol) {
    status = ConvergenceStatus::MaxEval;
    msg = "Maximum number of iterations has been exceeded.";
  } else if (std::isnan(gnorm) || std::isnan(fval) || xk.array().isNaN().any()) {
    status = ConvergenceStatus::Error;
    msg = "NaN result encountered.";
  } else {
    status = ConvergenceStatus::Success;
    msg = "bfgs: Optimization terminated successfully.";
    success = true;
  }

  return {xk, fval, gfk, Hk, fg.nfev(), k, status, success, msg};
}

/**
 * @brief The expected API of BFGS where the function to be minimized is
 * wrapped in CachedFG.
 *
 * BFGS which caches a function that accepts an `Eigen::VectorXd`, a
 * `double&`, and an `Eigen::VectorXd&`, writing the function value and
 * gradient to the output parameters.
 *
 * @param[in] fg A function to be minimized, which will be cached using CachedFG.
 * @param[in] x0 An initial value from which the function will be minimized.
 * @param[in] options An instance of `BfgsOptions` specifying the minimization routine parameters.
 *
 * @return A `BfgsResult` which contains information about the found, or inability to find, a minimum of the input function.
 */
template <typename Function>
inline BfgsResult bfgs(Function&& fg, const Vector &x0,
                       const BfgsOptions &options = BfgsOptions{}) {
  CachedFG cached_fg{fg};
  return minimize_bfgs(cached_fg, x0, options);
}

} // namespace bfgs

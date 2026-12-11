#include <probtf_core/bingham_moments.hpp>

#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace probtf_core {
namespace {

using Matrix4d = Eigen::Matrix4d;

void setError(std::string* output, const std::string& value) {
  if (output != nullptr) {
    *output = value;
  }
}

std::array<Matrix4d, 9> makeRotationForms() {
  std::array<Matrix4d, 9> forms;
  for (Matrix4d& form : forms) {
    form.setZero();
  }

  forms[0].diagonal() << 1.0, 1.0, -1.0, -1.0;
  forms[1](0, 3) = forms[1](3, 0) = -1.0;
  forms[1](1, 2) = forms[1](2, 1) = 1.0;
  forms[2](0, 2) = forms[2](2, 0) = 1.0;
  forms[2](1, 3) = forms[2](3, 1) = 1.0;

  forms[3](0, 3) = forms[3](3, 0) = 1.0;
  forms[3](1, 2) = forms[3](2, 1) = 1.0;
  forms[4].diagonal() << 1.0, -1.0, 1.0, -1.0;
  forms[5](0, 1) = forms[5](1, 0) = -1.0;
  forms[5](2, 3) = forms[5](3, 2) = 1.0;

  forms[6](0, 2) = forms[6](2, 0) = -1.0;
  forms[6](1, 3) = forms[6](3, 1) = 1.0;
  forms[7](0, 1) = forms[7](1, 0) = 1.0;
  forms[7](2, 3) = forms[7](3, 2) = 1.0;
  forms[8].diagonal() << 1.0, -1.0, -1.0, 1.0;
  return forms;
}

const std::array<Matrix4d, 9>& rotationForms() {
  static const std::array<Matrix4d, 9> forms = makeRotationForms();
  return forms;
}

std::size_t fourthIndex(int a, int b, int c, int d) {
  return static_cast<std::size_t>(((a * 4 + b) * 4 + c) * 4 + d);
}

struct NormalizerDerivatives {
  double constant = 0.0;
  Eigen::Vector4d first = Eigen::Vector4d::Zero();
  Matrix4d second = Matrix4d::Zero();
};

bool binghamNormalizerDerivatives(const Eigen::Vector4d& input_eigenvalues,
                                  int steps,
                                  NormalizerDerivatives* output,
                                  std::string* error) {
  if (steps < 1) {
    setError(error, "Bingham integration steps must be positive.");
    return false;
  }

  Eigen::Vector4d eigenvalues =
      input_eigenvalues.array() - input_eigenvalues.maxCoeff();
  constexpr double kPi = 3.141592653589793238462643383279502884;
  constexpr double kWd = 0.5;
  constexpr double kRatio = 2.5;
  constexpr double kMinimumSteps = 15.0;
  const double c = kMinimumSteps * kPi /
                   (kRatio * kRatio * (1.0 + kRatio) * kWd);
  const double d = 0.5 * c;
  const double h =
      std::sqrt(2.0 * kPi * d * (1.0 + kRatio) / (kWd * steps));
  const double p1 = std::sqrt(steps * h / kWd);
  const double p2 = std::sqrt(kWd * steps * h / 4.0);

  std::complex<double> constant_sum(0.0, 0.0);
  std::array<std::complex<double>, 4> first_sum;
  std::array<std::array<std::complex<double>, 4>, 4> second_sum;
  for (auto& value : first_sum) {
    value = std::complex<double>(0.0, 0.0);
  }
  for (auto& row : second_sum) {
    for (auto& value : row) {
      value = std::complex<double>(0.0, 0.0);
    }
  }

  const std::complex<double> imaginary(0.0, 1.0);
  for (int n = -steps - 1; n <= steps; ++n) {
    const double t = static_cast<double>(n) * h;
    const double weight = 0.5 * std::erfc(std::abs(t) / p1 - p2);
    std::array<std::complex<double>, 4> inverse;
    std::complex<double> function(1.0, 0.0);
    for (int index = 0; index < 4; ++index) {
      const std::complex<double> denominator(
          -eigenvalues(index) + c, t);
      inverse[index] = 1.0 / denominator;
      function /= std::sqrt(denominator);
    }
    const std::complex<double> common =
        weight * function * std::exp(imaginary * t);
    constant_sum += common;
    for (int row = 0; row < 4; ++row) {
      first_sum[row] += 0.5 * inverse[row] * common;
      for (int column = row; column < 4; ++column) {
        const double coefficient = 0.25 + (row == column ? 0.5 : 0.0);
        second_sum[row][column] +=
            coefficient * inverse[row] * inverse[column] * common;
      }
    }
  }

  const double factor = kPi * std::exp(c) * h;
  output->constant = factor * constant_sum.real();
  for (int row = 0; row < 4; ++row) {
    output->first(row) = factor * first_sum[row].real();
    for (int column = row; column < 4; ++column) {
      output->second(row, column) =
          factor * second_sum[row][column].real();
      output->second(column, row) = output->second(row, column);
    }
  }

  if (!std::isfinite(output->constant) || output->constant <= 0.0 ||
      !output->first.allFinite() || !output->second.allFinite()) {
    setError(error, "Bingham normalizer evaluation produced invalid values.");
    return false;
  }
  return true;
}

}  // namespace

BinghamRotationMoments diracRotationMoments(const Eigen::Quaterniond& unit) {
  const Eigen::Vector4d quaternion(unit.w(), unit.x(), unit.y(), unit.z());
  const Eigen::Matrix3d rotation = unit.toRotationMatrix();
  const Vector9d vector = Eigen::Map<const Vector9d>(rotation.data());
  return {quaternion * quaternion.transpose(), vector, vector * vector.transpose()};
}

BinghamRotationMoments uniformRotationMoments() {
  return {0.25 * Matrix4d::Identity(), Vector9d::Zero(), Matrix9d::Identity() / 3.0};
}

bool finiteBinghamRotationMoments(const Eigen::Matrix4d& parameter,
                                  int integration_steps,
                                  BinghamSecondMoment second_moment,
                                  BinghamRotationMoments* output,
                                  std::string* error) {
  std::array<double, 256> quaternion_fourth;
  Eigen::SelfAdjointEigenSolver<Matrix4d> solver(parameter);
  if (solver.info() != Eigen::Success) {
    setError(error, "Finite Bingham eigendecomposition failed.");
    return false;
  }

  NormalizerDerivatives derivatives;
  if (!binghamNormalizerDerivatives(solver.eigenvalues(), integration_steps,
                                    &derivatives, error)) {
    return false;
  }
  struct FourthTerm {
    int i;
    int j;
    int k;
    int ell;
    double value;
  };
  std::vector<FourthTerm> terms;
  for (int index = 0; index < 4; ++index) {
    terms.push_back({index, index, index, index,
                     derivatives.second(index, index) /
                         derivatives.constant});
  }
  for (int row = 0; row < 4; ++row) {
    for (int column = row + 1; column < 4; ++column) {
      const double value = derivatives.second(row, column) /
                           derivatives.constant;
      terms.push_back({row, row, column, column, value});
      terms.push_back({row, column, row, column, value});
      terms.push_back({row, column, column, row, value});
      terms.push_back({column, row, row, column, value});
      terms.push_back({column, row, column, row, value});
      terms.push_back({column, column, row, row, value});
    }
  }

  const Matrix4d& basis = solver.eigenvectors();
  for (int a = 0; a < 4; ++a) {
    for (int b = 0; b < 4; ++b) {
      for (int c = 0; c < 4; ++c) {
        for (int d = 0; d < 4; ++d) {
          double value = 0.0;
          for (const FourthTerm& term : terms) {
            value += basis(a, term.i) * basis(b, term.j) *
                     basis(c, term.k) * basis(d, term.ell) * term.value;
          }
          quaternion_fourth[fourthIndex(a, b, c, d)] = value;
        }
      }
    }
  }
  double unit_norm = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int k = 0; k < 4; ++k) {
      unit_norm += quaternion_fourth[fourthIndex(i, i, k, k)];
    }
  }
  if (!std::isfinite(unit_norm) || unit_norm <= 0.0) {
    setError(error, "Finite Bingham fourth-moment normalization failed.");
    return false;
  }
  for (double& value : quaternion_fourth) {
    value /= unit_norm;
  }

  Matrix4d quaternion_second;
  if (second_moment == BinghamSecondMoment::FourthMomentContraction) {
    quaternion_second.setZero();
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        for (int k = 0; k < 4; ++k) {
          quaternion_second(i, j) += quaternion_fourth[fourthIndex(i, j, k, k)];
        }
      }
    }
  } else {
    Eigen::Vector4d diagonal_second =
        derivatives.first / derivatives.constant;
    const double second_total = diagonal_second.sum();
    if (!std::isfinite(second_total) || second_total <= 0.0) {
      setError(error, "Finite Bingham second-moment normalization failed.");
      return false;
    }
    diagonal_second /= second_total;
    quaternion_second = solver.eigenvectors() * diagonal_second.asDiagonal() *
                        solver.eigenvectors().transpose();
  }
  output->quaternion_second = quaternion_second;
  const auto& forms = rotationForms();
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      output->mean_vector(row + 3 * column) =
          forms[static_cast<std::size_t>(row * 3 + column)]
              .cwiseProduct(quaternion_second)
              .sum();
    }
  }

  for (int vector_row = 0; vector_row < 9; ++vector_row) {
    const int row_a = vector_row % 3;
    const int column_a = vector_row / 3;
    const Matrix4d& form_a =
        forms[static_cast<std::size_t>(row_a * 3 + column_a)];
    for (int vector_column = 0; vector_column < 9; ++vector_column) {
      const int row_b = vector_column % 3;
      const int column_b = vector_column / 3;
      const Matrix4d& form_b =
          forms[static_cast<std::size_t>(row_b * 3 + column_b)];
      double value = 0.0;
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          for (int k = 0; k < 4; ++k) {
            for (int ell = 0; ell < 4; ++ell) {
              value += form_a(i, j) * form_b(k, ell) *
                       quaternion_fourth[fourthIndex(i, j, k, ell)];
            }
          }
        }
      }
      output->second_vector(vector_row, vector_column) = value;
    }
  }
  output->second_vector =
      (0.5 * (output->second_vector + output->second_vector.transpose())).eval();
  if (!output->mean_vector.allFinite() || !output->second_vector.allFinite()) {
    setError(error, "Bingham rotation moments are non-finite.");
    return false;
  }
  return true;
}

}  // namespace probtf_core

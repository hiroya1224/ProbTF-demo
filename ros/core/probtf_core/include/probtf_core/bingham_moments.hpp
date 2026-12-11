#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <string>

namespace probtf_core {

using Matrix9d = Eigen::Matrix<double, 9, 9>;
using Vector9d = Eigen::Matrix<double, 9, 1>;

struct BinghamRotationMoments {
  Eigen::Matrix4d quaternion_second;
  Vector9d mean_vector;
  Matrix9d second_vector;

  Matrix9d covariance() const {
    return second_vector - mean_vector * mean_vector.transpose();
  }
};

enum class BinghamSecondMoment {
  NormalizerDerivative,
  FourthMomentContraction,
};

BinghamRotationMoments diracRotationMoments(const Eigen::Quaterniond& unit);
BinghamRotationMoments uniformRotationMoments();

// The parameter is a validated symmetric matrix in wxyz order.
// Both conventions for E[qq^T] use the same fourth-moment quadrature.
// Rotation entries are column-major.
bool finiteBinghamRotationMoments(const Eigen::Matrix4d& parameter,
                                  int integration_steps,
                                  BinghamSecondMoment second_moment,
                                  BinghamRotationMoments* output,
                                  std::string* error);

}  // namespace probtf_core

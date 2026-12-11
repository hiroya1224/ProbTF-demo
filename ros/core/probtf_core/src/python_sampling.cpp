#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <probtf_core/bingham_moments.hpp>
#include <probtf_core/bingham_sampler.hpp>

#include <exception>
#include <stdexcept>
#include <string>

namespace {

struct Buffer {
  Py_buffer view{};
  ~Buffer() {
    if (view.obj != nullptr) {
      PyBuffer_Release(&view);
    }
  }
  bool get(PyObject* object, bool writable) {
    return PyObject_GetBuffer(object, &view,
        PyBUF_FORMAT | PyBUF_ND | PyBUF_C_CONTIGUOUS |
        (writable ? PyBUF_WRITABLE : 0)) == 0;
  }
  bool isDoubleArray(int dimensions) const {
    return view.ndim == dimensions && view.itemsize == sizeof(double) &&
           view.format != nullptr && std::string(view.format) == "d";
  }
  bool isMatrix() const { return isDoubleArray(2); }
  bool square(Py_ssize_t size) const {
    return isMatrix() && view.shape[0] == size && view.shape[1] == size;
  }
  bool vector(Py_ssize_t size) const {
    return isDoubleArray(1) && view.shape[0] == size;
  }
};

PyObject* sampleBingham(PyObject*, PyObject* args) {
  PyObject* parameter_object;
  PyObject* output_object;
  PyObject* seed_object;
  if (!PyArg_ParseTuple(args, "OOO:sample_bingham", &parameter_object,
                        &output_object, &seed_object)) {
    return nullptr;
  }
  const unsigned long long seed = PyLong_AsUnsignedLongLong(seed_object);
  if (PyErr_Occurred()) {
    return nullptr;
  }
  Buffer parameter;
  Buffer output;
  if (!parameter.get(parameter_object, false) || !output.get(output_object, true)) {
    return nullptr;
  }
  if (!parameter.isMatrix() || !output.isMatrix() ||
      parameter.view.shape[0] < 2 ||
      parameter.view.shape[0] != parameter.view.shape[1] ||
      output.view.shape[1] != parameter.view.shape[0]) {
    PyErr_SetString(PyExc_ValueError,
        "Expected contiguous float64 parameter (q,q) and writable output (n,q), q >= 2.");
    return nullptr;
  }
  try {
    using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::Map<const RowMatrix> matrix(
        static_cast<const double*>(parameter.view.buf), parameter.view.shape[0],
        parameter.view.shape[1]);
    const auto sampler = probtf_core::BinghamSampler::fromParameterMatrix(matrix);
    std::mt19937_64 engine(seed);
    probtf_core::StandardSamplingRandomSource<std::mt19937_64> random(engine);
    probtf_core::BinghamSamplingStatistics statistics;
    std::exception_ptr failure;
    PyThreadState* state = PyEval_SaveThread();
    try {
      sampler.drawBatch(static_cast<std::size_t>(output.view.shape[0]), random,
                        static_cast<double*>(output.view.buf), &statistics);
    } catch (...) {
      failure = std::current_exception();
    }
    PyEval_RestoreThread(state);
    if (failure) {
      std::rethrow_exception(failure);
    }
    return Py_BuildValue("dK", sampler.proposalScale(),
                         static_cast<unsigned long long>(statistics.proposals));
  } catch (const std::invalid_argument& error) {
    PyErr_SetString(PyExc_ValueError, error.what());
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
  }
  return nullptr;
}

PyObject* rotationMoments(PyObject*, PyObject* args) {
  const char* kind_name;
  PyObject* parameter_object;
  PyObject* reference_object;
  PyObject* quaternion_second_object;
  PyObject* rotation_mean_object;
  PyObject* rotation_covariance_object;
  int integration_steps;
  if (!PyArg_ParseTuple(args, "sOOiOOO:rotation_moments", &kind_name, &parameter_object,
                        &reference_object, &integration_steps, &quaternion_second_object,
                        &rotation_mean_object, &rotation_covariance_object)) {
    return nullptr;
  }
  Buffer parameter;
  Buffer reference;
  Buffer quaternion_second;
  Buffer rotation_mean;
  Buffer rotation_covariance;
  if (!parameter.get(parameter_object, false) || !reference.get(reference_object, false) ||
      !quaternion_second.get(quaternion_second_object, true) ||
      !rotation_mean.get(rotation_mean_object, true) ||
      !rotation_covariance.get(rotation_covariance_object, true)) {
    return nullptr;
  }
  if (!parameter.square(4) || !reference.vector(4) || !quaternion_second.square(4) ||
      !rotation_mean.vector(9) || !rotation_covariance.square(9)) {
    PyErr_SetString(PyExc_ValueError,
                    "Rotation moments require float64 arrays of shapes (4,4), (4,), (4,4), (9,), (9,9).");
    return nullptr;
  }
  using RowMatrix4 = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
  using RowMatrix9 = Eigen::Matrix<double, 9, 9, Eigen::RowMajor>;
  try {
    const std::string kind(kind_name);
    probtf_core::BinghamRotationMoments moments;
    if (kind == "dirac") {
      const auto* q = static_cast<const double*>(reference.view.buf);
      moments = probtf_core::diracRotationMoments(Eigen::Quaterniond(q[0], q[1], q[2], q[3]));
    } else if (kind == "uniform") {
      moments = probtf_core::uniformRotationMoments();
    } else if (kind == "finite_bingham") {
      const Eigen::Map<const RowMatrix4> matrix(static_cast<const double*>(parameter.view.buf));
      std::string error;
      if (!probtf_core::finiteBinghamRotationMoments(
              matrix, integration_steps, probtf_core::BinghamSecondMoment::FourthMomentContraction,
              &moments, &error)) {
        PyErr_SetString(PyExc_FloatingPointError, error.c_str());
        return nullptr;
      }
    } else {
      PyErr_SetString(PyExc_ValueError, "Unknown Bingham orientation kind.");
      return nullptr;
    }
    Eigen::Map<RowMatrix4> second(static_cast<double*>(quaternion_second.view.buf));
    Eigen::Map<probtf_core::Vector9d> mean(static_cast<double*>(rotation_mean.view.buf));
    Eigen::Map<RowMatrix9> covariance(static_cast<double*>(rotation_covariance.view.buf));
    second = moments.quaternion_second;
    mean = moments.mean_vector;
    covariance = moments.covariance();
    Py_RETURN_NONE;
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    return nullptr;
  }
}

PyMethodDef methods[] = {
    {"sample_bingham", sampleBingham, METH_VARARGS,
     "Draw exp(x' A x) on S^(q-1) using the shared C++ BACG implementation.\n"
     "Arguments: float64 parameter (q,q), writable float64 output (n,q), uint64 seed.\n"
     "Returns (optimal_b, proposal_count)."},
    {"rotation_moments", rotationMoments, METH_VARARGS,
     "Evaluate joint quaternion and column-major rotation moments using the shared C++ kernel."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_sampling",
    "ROS-independent C++ Bingham sampling and rotation moments.",
    -1, methods, nullptr, nullptr, nullptr, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__sampling() { return PyModule_Create(&module); }

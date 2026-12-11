from runpy import run_path

from setuptools import find_packages, setup


PACKAGE_ROOTS = (
    "ros/core/probtf_core/src",
    "ros/estimators/probtf_estimators/src",
    "ros/examples/relative_coords_from_paired_imu/src",
    "ros/examples/deflecomp/deflecomp_core/src",
    "ros/examples/deflecomp/deflecomp_examples/src",
    "ros/examples/deflecomp/deflecomp_sim/src",
    "ros/examples/grape-param-estim/src",
    "ros/examples/prob_artag_detector/src",
    "ros/examples/symaware_grasp/src",
    "ros/examples/probtf_switch_press_demo/src",
)

packages = []
package_dir = {}
for source_root in PACKAGE_ROOTS:
    discovered = find_packages(where=source_root)
    packages.extend(discovered)
    for package in discovered:
        top_level = package.split(".", 1)[0]
        package_dir.setdefault(top_level, "{}/{}".format(source_root, top_level))

setup(
    packages=packages,
    package_dir=package_dir,
    ext_modules=[run_path("ros/core/probtf_core/native_build.py")["sampling_extension"](
        "ros/core/probtf_core")],
)

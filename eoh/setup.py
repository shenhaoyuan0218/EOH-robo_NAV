from setuptools import find_packages, setup

setup(
    name="eoh",
    version="1.1.0",
    author="Fei Liu et al. (Extended with Nav-EoH for Autonomous Robotics)",
    description=(
        "Evolution of Heuristics (EoH) extended with physics-informed "
        "safety-gated co-evolution and ROS 2 C++17 transpilation"
    ),
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
    ],
    extras_require={
        "remote": ["requests", "joblib"],
        "plot": ["matplotlib>=3.7"],
    },
    test_suite="tests",
)

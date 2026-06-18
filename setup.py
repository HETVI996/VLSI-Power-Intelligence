from setuptools import setup, find_packages

setup(
    name="vlsi_power_prediction",
    version="0.1.0",
    author="Hetvi",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
    ],
)
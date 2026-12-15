"""Package metadata for the PSD codebase."""

from setuptools import find_packages, setup

with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="psd",
    version="0.1.0",
    description=(
        "Personalised Speculative Decoding (PSD): "
        "dual-gated relaxed speculative decoding for personalised LMs."
    ),
    long_description=open("README.md").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="Anonymous",
    license="Apache-2.0",
    packages=find_packages(exclude=("scripts", "tests")),
    python_requires=">=3.9",
    install_requires=requirements,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: POSIX :: Linux",
    ],
)

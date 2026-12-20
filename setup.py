"""Build the native surrogate PT-MAKLA extension."""

import os

from setuptools import Extension, setup


include = os.environ.get("PYTEMPEH_PYBIND11_INCLUDE")
if include is None:
    from pybind11 import get_include

    include = get_include()

compile_args = ["/std:c++17", "/O2"] if os.name == "nt" else [
    "-std=c++17", "-O3", "-pthread", "-Wall", "-Wextra",
]
link_args = [] if os.name == "nt" else ["-pthread"]

setup(ext_modules=[Extension(
    "pyTEMPEH._native",
    sources=["cpp/bindings.cpp", "cpp/models.cpp", "cpp/sampler.cpp"],
    depends=["cpp/models.hpp", "cpp/sampler.hpp"],
    include_dirs=[include],
    language="c++",
    extra_compile_args=compile_args,
    extra_link_args=link_args,
)])

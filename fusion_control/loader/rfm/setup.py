import os
from setuptools import setup, Extension
from Cython.Build import cythonize

setup(
    ext_modules = cythonize([
        Extension(
            name="rfmio", sources=["rfmio.pyx"],
            libraries=["rfm2g"],
            library_dirs=["/usr/lib64/rfm2g"],
            include_dirs=["/usr/lib64/rfm2g"],
        ),
    ]),
    script_args=['build_ext', '--inplace']
)
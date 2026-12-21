# pip install --no-build-isolation .   (needs the torch it will run against)
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name="ringlink",
    version="0.4.0",
    packages=["ringlink"],
    package_dir={"ringlink": "python/ringlink"},
    ext_modules=[
        CppExtension(
            "ringlink._C",
            ["python/backend.cpp", "src/transport.cpp", "src/comm.cpp"],
            include_dirs=["include"],
            extra_compile_args=["-O3", "-std=c++17"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

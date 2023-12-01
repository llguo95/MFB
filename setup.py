from setuptools import setup, find_packages

setup(
    name='mfb',
    version='0.1.0',
    description='multi-fidelity benchmarking',
    author='Leo Guo',
    author_email='L.L.Guo@tudelft.nl',
    url='https://github.com/llguo95/MFB',
    package_dir={'': "src"},
    packages=find_packages("src"),
)

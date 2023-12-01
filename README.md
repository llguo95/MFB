# Multi-Fidelity Benchmarking

![MFB](mfb_logo.svg)

<!-- [![Python](https://img.shields.io/pypi/pyversions/f3dasm)](https://www.python.org)
[![pypi](https://img.shields.io/pypi/v/f3dasm.svg)](https://pypi.org/project/f3dasm/) -->
[![GitHub license](https://img.shields.io/badge/License-MIT-blue)](https://github.com/bessagroup/mfb)

[**Documentation**](https://bessagroup.github.io/f3dasm/)
| [**GitHub**](https://github.com/bessagroup/mfb)
| [**Getting started**](#getting-started)
| [**Tutorials**](https://github.com/bessagroup/MFB/tree/main/notebooks/tutorials)

This is `MFB`, a Python library designed to facilitate the benchmarking of single- and multi-fidelity data-driven design methods.

## What is `MFB`?
### Why is `MFB` needed?
- Data-driven Bayesian machine learning methods are well established and widely used in design optimization. [[1](#1-christopher-ki-williams-and-carl-edward-rasmussen-gaussian-processes-for-machine-learning-vol-2-3-mit-press-cambridge-ma-2006), [2](#2-bobak-shahriari-et-al-taking-the-human-out-of-the-loop-a-review-of-bayesian-optimization-in-proceedings-of-the-ieee-1041-2015-pp-148–175)]


- Computational models used in engineering are expensive, but often give rise to a range of sub-models that introduce a cost-accuracy trade-off. Such a model is called a *multi-fidelity* model, as opposed to *single-fidelity* models.
- Single-fidelity methods such as Gaussian process regression (GPR) and Bayesian optimization (BO) - essentially repeated GPR - are easily implemented [[3](#3-peter-i-frazier-a-tutorial-on-bayesian-optimization-in-arxiv-preprint-arxiv180702811-2018)], and various popular off-the-shelf machine learning frameworks contain functionalities to do so, e.g. [scikit-learn](https://scikit-learn.org/stable/modules/gaussian_process.html) and [TensorFlow](https://www.tensorflow.org/probability/examples/Gaussian_Process_Regression_In_TFP). Moreover, specialized packages have been created to facilitate GP and BO manipulations, most notably [GPyTorch](https://gpytorch.ai/) and [GPy](http://sheffieldml.github.io/GPy/) and their counterparts [BoTorch](https://botorch.org/) and [GPyOpt](https://sheffieldml.github.io/GPyOpt/).
- As the name suggests, single-fidelity methods only suitable for a single data source, which means that these cannot exploit a potentially existing fidelity trade-off to reduce the computational cost of obtaining data.
- To bridge this gap, multi-fidelity methods have been developed in the past with regards to GPR [[4](#4-marc-c-kennedy-and-anthony-ohagan-predicting-the-output-from-a-complex-com-puter-code-when-fast-approximations-are-available-in-biometrika-871-2000-pp-1–13), [5](#5-chris-williams-edwin-v-bonilla-and-kian-m-chai-multi-task-gaussian-process-prediction-in-advances-in-neural-information-processing-systems-2007-pp-153–160), [6](#6-haitao-liu-jianfei-cai-and-yew-soon-ong-remarks-on-multi-output-gaussian-process-regression-in-knowledge-based-systems-144-2018-pp-102–121)] as well as BO [[7](#7-ping-jiang-et-al-variable-fidelity-lower-confidence-bounding-approach-for-engineering-optimization-problems-with-expensive-simulations-in-aiaa-journal-5712-2019-pp-5416–5430)] to exploit the fidelity trade-off to reduce computational cost while maintaining predictive quality. 
- However, there are no rigorous and comprehensive studies comparing such methods with single-fidelity counterparts, let alone ones that are reproducible on an open-source basis.
- Conclusion: an open-source framework to perform reproducible multi-fidelity benchmarking (`MFB`) is required to gain a more complete understanding of the benefits and pitfalls of multi-fidelity Bayesian machine learning methods.
### What does `MFB` facilitate?
- Reproducible, start-to-finish **benchmark studies** to compare and visualize single- against multi-fidelity methods. 
- **Comprehensive tutorials** on *how* to reproduce these benchmark studies.
- Possibilities to **add new implementations** to the benchmark due to modular code design.

## Getting started
NOTE: these instructions are primarily intended for Linux machines. Please contact us if other installation procedures are required.

### 1. Clone the `MFB` repository

```
git clone https://github.com/bessagroup/MFB.git
```

### 2. Set up a dedicated Python (version 3.7+) environment
For this, it is recommend to use conda:

```
conda create -n mfb_env python=3.8
conda activate mfb_env
```

### 3. Install the dependency requirements
Install the required packages indicated in `requirements.txt`. This is most conveniently done using `pip`:
```
pip install -r requirements.txt
```
Afterwards, navigate to the cloned `MFB` repository folder location, and install the `MFB` in editable mode:
```
pip install -e .
```
Finally, it is recommended to check if the package has installed correctly by opening a terminal and executing:
```
$ python -c "import mfb"
```

### 4. Follow any of the accompanying tutorials
- [Single-fidelity Gaussian process regression](/notebooks/tutorials/mfb_sogpr.ipynb)
- [Multi-fidelity Gaussian process regression](/notebooks/tutorials/mfb_sfbo.ipynb)
- [Single-fidelity Bayesian optimization](/notebooks/tutorials/mfb_mfgpr.ipynb)
- [Multi-fidelity Bayesian optimization](/notebooks/tutorials/mfb_mfbo.ipynb)
- [Gaussian process regression benchmarking](/notebooks/tutorials/mfb_gpr_benchmark.ipynb)
- [Bayesian optimization benchmarking](/notebooks/tutorials/mfb_bo_benchmark.ipynb)

## Authorship
This repository is created, developed and maintained by [Leo Guo](https://github.com/llguo95/) (L.L.Guo@tudelft.nl)

## References
###### [1] Christopher KI Williams and Carl Edward Rasmussen. Gaussian processes for machine learning. Vol. 2. 3. MIT press Cambridge, MA, 2006.
###### [2] Bobak Shahriari et al. “Taking the human out of the loop: A review of Bayesian optimization”. In: Proceedings of the IEEE 104.1 (2015), pp. 148–175.
###### [3] Peter I Frazier. “A tutorial on bayesian optimization”. In: arXiv preprint arXiv:1807.02811 (2018).
###### [4] Marc C Kennedy and Anthony O’Hagan. “Predicting the output from a complex com-puter code when fast approximations are available”. In: Biometrika 87.1 (2000), pp. 1–13.
###### [5] Chris Williams, Edwin V Bonilla, and Kian M Chai. “Multi-task Gaussian process prediction”. In: Advances in neural information processing systems (2007), pp. 153–160.
###### [6] Haitao Liu, Jianfei Cai, and Yew-Soon Ong. “Remarks on multi-output Gaussian process regression”. In: Knowledge-Based Systems 144 (2018), pp. 102–121.
###### [7] Ping Jiang et al. “Variable-fidelity lower confidence bounding approach for engineering optimization problems with expensive simulations”. In: AIAA Journal 57.12 (2019), pp. 5416–5430.
# xgb-mapper

A Python package for topological data analysis using a sequence (additive ensemble) of MAPPER cluster models that are recursively trained on the loss gradients \& hessians of the previous state ensemble. Extreme gradient boosting is a tree-boosting method proposed by Tianqi Chen and Carlos Guestrin in 2016 [[1]](#1). This project is not affiliated with XGBoost, but it is inspired by it.


## Features

- **Cubical Cover Generation**: Create cubical covers of data spaces with configurable intervals and overlap
- **XGBoost Integration**: Leverages XGBoost for building ensemble models
- **Topological Data Analysis**: Enables analysis of data using topological methods
- **Cluster Modeling**: Provides tools for creating and using cluster models in ML workflows

## Installation

You can install xgb-mapper directly from PyPI:

```bash
pip install xgb-mapper
```

Or install from source:

```bash
git clone https://github.com/yourusername/tda-cluster-model.git
cd tda-cluster-model
pip install -e .
```

## Usage Examples

### Base MAPPER Usage
The base MAPPER
```python
from xgb_mapper import XGBMapper

# Initialize mapper
mapper = XGBMapper(
    n_learners=10,
    type="regressor",
    regularization="l2", #or 'l1' or True. If True, default to 'l2' for regressor
    cluster = 'DBSCAN' # or 'HDBSCAN'
    learning_rate=0.1,
    reg_coef=0.01,
    init_learner = 'mean', # or 'mapper'
    n_intervals = 5
)

# Fit the model
mapper.fit(X, y)

# Make predictions
predictions = mapper.predict(X_test)
```


### XGBMapper Basic Usage

```python
from xgb_mapper import XGBMapper

# Initialize mapper
mapper = XGBMapper(
    n_learners=10,
    type="regressor",
    regularization="l2", #or 'l1' or True. If True, default to 'l2' for regressor
    cluster = 'DBSCAN' # or 'HDBSCAN'
    learning_rate=0.1,
    reg_coef=0.01,
    init_learner = 'mean', # or 'mapper'
    n_intervals = 5
)

# Fit the model
mapper.fit(X, y)

# Make predictions
predictions = mapper.predict(X_test)
```

### XGBMapper Advanced Usage


## Model Summary

The Newton-Raphson Method [[2]](#2) is used in function space to iteratively train small models or "weak learners" and adjust the course of the ensemble in order to minimize the loss function.

The MAPPER Algorithm [[3]](#3) is a qualitative analysis method of complex datasets for the decomposition of data into topological compoments. This gives the analyst a means to understand data according to some lens function of that data (typically via principal component analysis) and a clustering method (say DBSCAN or HDBSCAN). [Giotto-tda](https://github.com/giotto-ai/giotto-tda) is a Python project that aims to consolidate many of these TDA tools into neat, scikit-learn compatible modules. <b>xgb-mapper</b> relies on the mapper pipelines and Cubical Covers within this package to function [[4]](#4)

The MAPPER Algorithm itself is used to analyze a 2-tensor dataset, $X$, by a (sometimes fuzzy) subdivision of the output of some lens function/cover of $X$. One could also look at subdivisions of an output of an associated array, $y$, under the assumption that it is some function of $X$. Via this subdivision we can tease apart patterns in $X$ and use a clustering algorithm on the pre-image of each subdivision of $y$. When we give the subdivision an overlap, often reffered to as the "gain" of the covering. A topological graph can then be constructed, where each node corresponds to a cluster of some pre-image, and edges are formed between nodes wheneve a point belongs to two clusters. This is the MAPPER graph. For an overview of the MAPPER Algorithm and its various implementations, the [following 2025 review](https://arxiv.org/pdf/2504.09042) by Madukpe, et. al. is extremely helpful.

Now assign to each cluster both a representative centroid and a representative value. The representative value is just the average value of $y$  within a cluster. The representative weighted value is then the weighted value of the representative value using the relative size of each cluster as the weight.

If X takes on values in some topological space $\mathcal{X}\subset \mathbf{R}^d$, we can define a `regressor` $f:\mathcal{X}\to\mathbf{R}$ that takes the weighted representative value as the centroid it is closest to. (Or if it is closest to multiple centroids, it will take the average of those)

The more subdivisions there are and the smaller the epsilon paramater in the clustering algorithm, the finer the resolution of the mapper. To construct a "weak" learner, we fix the number of subdivisions and the epsilon parameter.

When we apply a sigmoid function to the output, we can model the probability of $y$ taking on a value in $\{0,1\}$, i.e. a binary-logistic model.

The XGBMapper will instead train a sequence of MAPPER regressors. When the use case is to model a binary logistic model, we pass the sum of the regressors to a sigmoid function as the final output.

## Model Details (Quick Maths)

The Newton-Raphson method here will calculate the functional gradients and hessians of the loss functional $\mathcal{L}$. When the model type is a regressor, we take the standard mean square error:

$$
\mathcal{L}(f_{n},y)=\frac{1}{2}\big(f_{n}-y\big)^2
$$

so that

$$g_n:=\frac{\delta \mathcal{L}}{\delta f_n}=\big(f_n-y\big)\newline
h_n:=\frac{\delta^2\mathcal{L}}{\delta f_n^2}=1
$$

Now train another MAPPER regressor $\phi_{n+1}$ on $-\frac{g_n}{h_n}$
And then define:

$$ f_{n+1}:=f_n+\phi_{n+1}$$

When the model type is binary logistic, we take $\mathcal{L}$ to be the binary cross-entropy of $\sigma\circ f_n$ against the label $y$:

$$
\mathcal{L}(f_{n},y)=-\sigma(f_n)y-(1-\sigma(f_n))(1-y)
$$

so that

$$g_n:=\frac{\delta \mathcal{L}}{\delta f_n}=\sigma(f_n)-y\newline
h_n:=\frac{\delta^2\mathcal{L}}{\delta f_n^2}=\sigma(f_n)(1-\sigma(f_n))
$$

Now train another MAPPER regressor $\phi_{n+1}$ on $-\frac{g_n}{h_n}$
And then define:

$$ f_{n+1}:=f_n+\phi_{n+1},\newline
F_{n+1}=\sigma\circ f_{n+1}$$


## Regularization




## The Math
Extreme gradient boosting is the ML flavor [^1]

## Package Structure

- `CubicalCover`: Class for creating cubical covers of data spaces
- `XGBMapper`: Main class for building ensemble models using XGBoost
- `InitLearner`: Helper class for initializing learners in the ensemble
- `Ensemble`: Module for managing ensemble operations

## Dependencies

- Python 3.12+
- giotto-tda == 0.6.2
- scikit-learn == 1.3.2

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request with your changes.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgements

This package is inspired by topological data analysis techniques and ensemble learning methods.

## References

## References
<a id="1">[1]</a> 
Chen T., Guestrin C. (2016)
[XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)

<a id="2">[2]</a>
Wikipedia [Newton-Raphson Method](https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization)

<a id="3">[3]</a>
Singh, G., Mémoli, F., Carlsson, G. (2007)
[Topological Methods for the Analysis of High Dimensional
Data Sets and 3D Object Recognition](https://research.math.osu.edu/tgda/mapperPBG.pdf)
Eurographics Symposium on Point-Based Graphics

<a id="4">[4]</a>
Giotto-tda [MAPPER Quickstart](https://giotto-ai.github.io/gtda-docs/0.2.0/notebooks/mapper_quickstart.html)

<a id="5">[5]</a>
[](https://arxiv.org/pdf/2504.09042)
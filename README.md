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
There are two usable models in this package. The first is the MAPPER Regressor/Classifier called `BaseMapper`. These are used as the base "weak learners" for `XGBMapper`. The titular `XGBMapper` is the intended use for this package and has some more customizability.

### Base MAPPER Usage
In the `BaseMapper` examples, it is recommended to not provide `n_intervals` or `delta` parameters. The optimal ones are computed in the `fit()` method when they are not supplied.

This is *not* the case for `XGBMapper`. See details in XGBMapper Usage for those.

Breakdown of used parameters:
- `cover`: This can only be `'cubical'` (default).
- `cluster`: This can be `'DBSCAN'` (default) or `'HDBSCAN'`.
- `type`: This can be `'regressor'` (default) or `'binary:logistic'`.
- `n_intervals`: The number of sub-intervals used in subdivision of $y$ array for mapper pipeline. Do not include or set to `None` (default) to automatically compute.
- `gain`: This is a float between 0 and 1, fractional overlap used in cube cover of $y$ array for mapper pipeline. Will use `0.3` as default.
- `min_cluster_size`: Used in `HDBSCAN` as cluster cutoff in this cluster method.
- `min_samples`: 
    - `type = 'DBSCAN'`: core point classification cutoff in this cluster method. Uses 2 by default.
    - `type = 'HDBSCAN'`: $k$-nearest neighbor parameter in this cluster method. Use `min_cluster_size` if None or not provided.
- `delta`: Positive float used as neighborhood-epsilon parameter in `DBSCAN`/`HDBSCAN`
- `threshold`: Probability threshold in `predict()` method when type is `'binary:logistic'`
- `smoothing`: This can be `True` (default) or `False`. This determines if the cluster representative values are "smoothed" or not. Smoothing is just taking the average values of its own cluster value and those "adjacent" to it. Setting this `False` will use the cluster representative value and not the weighted cluster representative value for the final output.

#### The BaseMapper for a regressor with the DBSCAN cluster:

```python
from xgb_mapper.base_mapper import BaseMapper

# Initialize mapper
reg_mapper = BaseMapper(
        cluster="DBSCAN", #Or use HDBSCAN
        type="regressor",
        n_intervals=5, #Or do not include to be automatically computed, used in mapper pipeline
        gain=0.3, #Default value, overlap fraction for target subdivision
        delta=0.1, #Or do not include to be automatically computed, used in both cluster methods
)

# Fit the model
reg_mapper.fit(X, y)

# Make predictions
predictions = reg_mapper.predict(X_test)
```
#### The BaseMapper for a regressor with the HDBSCAN cluster:
```python
from xgb_mapper.base_mapper import BaseMapper

# Initialize mapper
reg_mapper = BaseMapper(
        cluster="HDBSCAN", #Or use HDBSCAN
        type="regressor",
        n_intervals=5, #Or do not include to be automatically computed, used in mapper pipeline
        gain=0.3, #Default value, overlap fraction for target subdivision
        min_cluster_size= 5, #Default value, used in HDBSCAN
        min_samples=2, #Default value, used in HDBSCAN
        delta=0.1, #Or do not include to be automatically computed, used in both cluster methods
        threshold=0.5, #Default probability threshold for binary:logistic models

)

# Fit the model
reg_mapper.fit(X, y)

# Make predictions
predictions = reg_mapper.predict(X_test)
```


### XGBMapper Basic Usage



Parameters used across the weak learners:
- `cover`: This can only be `'cubical'` (default).
- `cluster`: This can be `'DBSCAN'` (default) or `'HDBSCAN'`.
- `type`: This can be `'regressor'` (default) or `'binary:logistic'`.
- `n_intervals`: The number of sub-intervals used in subdivision of $y$ array for mapper pipeline. Do not include or set to `None` (default) to automatically compute. <b>Recommended to set to a static number like 5.</b>
- `gain`: This is a float between 0 and 1, fractional overlap used in cube cover of $y$ array for mapper pipeline. Will use `0.3` as default.
- `min_cluster_size`: Used in `HDBSCAN` as cluster cutoff in this cluster method.
- `min_samples`: 
    - `type = 'DBSCAN'`: core point classification cutoff in this cluster method. Use 5 by default.
    - `type = 'HDBSCAN'`: $k$-nearest neighbor parameter in this cluster method. Use `min_cluster_size` if None or not provided.
- `delta`: Positive float used as neighborhood-epsilon parameter in `DBSCAN`/`HDBSCAN`. <b>Recommended to leave alone or use `None`</b>
- `threshold`: Probability threshold in `predict()` method when type is `'binary:logistic'`
- `smoothing`: This can be `True` (default) or `False`. This determines if the cluster representative values are "smoothed" or not. Smoothing is just taking the average values of its own cluster value and those "adjacent" to it. Setting this `False` will use the cluster representative value and not the weighted cluster representative value for the final output.

Additional parameters used exclusively in XGBMapper:
- `n_learners`: The number of learners to be used in the ensemble, i.e. the number of MAPPER Regressors trained. Default is 10.
- `regularization`:
    - `'l1'`: Use L1 regularization when type is `'regressor'`, else use entropy regularization when type is `'binary:logistic'`
    - `'l2'`: Use L2 regularization when type is `'regressor'`, else use entropy regularization when type is `'binary:logistic'`
    - `True`: When True, use L2 for `'regressor'` type and entropy regularization for `'binary:logistic'` type.
    - `None`: When None or not supplied, no regularization is applied.
- `learning_rate`: The rate at which this model learns, this is $\eta$ in the model summary below. Uses 0.1 as default.
- `reg_coef`: This is the regularization coefficient. A hyperparameter to be tuned. Uses 0.1 as default.
- `init_learner`: This can be `'mean'` or `'mapper'`. This determines whether or not the first learner should also be a mapper, or a just return the average $y$ value in the training set. Can be used for stability. Defaults to `'mean'`.
- `adaptive_interval`: If set to `True`, it will attempt to adaptively update the `n_intervals` in the `BaseMapper` learners. <b>Highly experimental, recommended to leave alone or set to `None`</b>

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

Now assign to each cluster both a representative centroid and a representative value. The representative value is just the average value of $y$  within a cluster. The representative weighted value is then the weighted value of the representative value using the relative size of each cluster as the weight. The size of the cluster is the number of points that the cluster is comprised of.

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

$$ f_{n+1}:=f_n+\eta\cdot\phi_{n+1}$$

When the model type is binary logistic, we take $\mathcal{L}$ to be the binary cross-entropy of $\sigma\circ f_n$ against the label $y$:

$$
\mathcal{L}(f_{n},y)=-\sigma(f_n)\cdot y-\big(1-\sigma(f_n)\big)\cdot\big(1-y\big)
$$

so that

$$g_n:=\frac{\delta \mathcal{L}}{\delta f_n}=\sigma(f_n)-y\newline
h_n:=\frac{\delta^2\mathcal{L}}{\delta f_n^2}=\sigma(f_n)\cdot(1-\sigma(f_n))
$$

Now train another MAPPER regressor $\phi_{n+1}$ on $-\frac{g_n}{h_n}$
And then define:

$$ f_{n+1}:=f_n+\eta\cdot\phi_{n+1},\newline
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
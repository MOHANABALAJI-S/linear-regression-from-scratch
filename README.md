# Linear Regression From Scratch (NumPy)

A beginner-friendly implementation of **simple and multiple linear regression** using NumPy and batch gradient descent. The model, cost function, gradient and optimization loop are written from scratch. Scikit-learn is used only for the train/test split and the final `LinearRegression` sanity-check comparison.

## What this project demonstrates

- Hypothesis function: `h(X) = Xθ`
- Mean Squared Error (MSE) cost function
- Analytical gradient of the cost function
- Batch gradient descent
- Simple linear regression (one feature)
- Multiple linear regression (all available features)
- Training-only feature standardization
- Manual test MSE and R² calculations
- Cost convergence plots
- Comparison against scikit-learn on the exact same train/test split

## Dataset

This repository includes `dataset/diabetes.csv`, a real-world diabetes progression dataset distributed with scikit-learn's dataset collection. It contains 442 observations, 10 numeric input features and a continuous numeric target.

The CSV is bundled in this repository, so the experiment does not need to download the dataset at runtime. The feature names are:

`age`, `sex`, `bmi`, `bp`, `s1`, `s2`, `s3`, `s4`, `s5`, `s6`

The simple model uses `bmi`. The multiple model uses all 10 features.

## Project structure

```text
linear-regression-from-scratch/
├── dataset/
│   └── diabetes.csv
├── results/
│   ├── simple_cost.png
│   └── multiple_cost.png
├── src/
│   ├── __init__.py
│   ├── evaluation.py
│   ├── linear_regression.py
│   ├── preprocessing.py
│   └── visualization.py
├── main.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.9 or newer is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/linear-regression-from-scratch.git
cd linear-regression-from-scratch
```

### 2. Create and activate a virtual environment (recommended)

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python main.py
```

The terminal prints the manual MSE and R² for both models alongside scikit-learn's metrics. It also prints coefficient comparisons. The cost plots are saved under `results/`.

## The mathematics

### 1. Hypothesis

For `m` observations and `n` features, add a leading column of ones to the feature matrix to represent the intercept:

\[
X =
\begin{bmatrix}
1 & x_{11} & \cdots & x_{1n}\\
1 & x_{21} & \cdots & x_{2n}\\
\vdots & \vdots & \ddots & \vdots\\
1 & x_{m1} & \cdots & x_{mn}
\end{bmatrix}
\]

The parameter vector is:

\[
\theta = [\theta_0,\theta_1,\ldots,\theta_n]^T
\]

Predictions are calculated with matrix multiplication:

\[
h_\theta(X) = X\theta
\]

### 2. Mean Squared Error cost

The cost measures the average squared difference between predictions and actual target values:

\[
J(\theta) = \frac{1}{m}\sum_{i=1}^{m}
(h_\theta(x^{(i)}) - y^{(i)})^2
\]

A lower cost means predictions are, on average, closer to the actual values.

### 3. Gradient derivation

Differentiate the cost with respect to each parameter. In matrix form:

\[
\nabla_\theta J(\theta) =
\frac{2}{m}X^T(X\theta-y)
\]

This gradient points in the direction of increasing cost. To reduce the cost, move the parameters in the opposite direction.

### 4. Gradient descent update

For learning rate `α`, update all parameters simultaneously:

\[
\theta := \theta - \alpha \nabla_\theta J(\theta)
\]

The project repeats this update 5,000 times and records the cost after every iteration. The generated plots show whether the optimization is converging.

## Evaluation metrics (implemented manually)

### Mean Squared Error

\[
MSE = \frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2
\]

Lower is better.

### R-squared

\[
R^2 = 1 -
\frac{\sum_{i=1}^{m}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{m}(y_i-\bar{y})^2}
\]

An R² value closer to 1 indicates that the model explains more of the variation in the test targets. R² can be negative when the model performs worse than predicting the test-set mean.

Neither metric uses a scikit-learn evaluation function; both are implemented in `src/evaluation.py`.

## Fair comparison

- Both models receive the same training and test rows (`random_state=42`).
- The standardizer is fitted only on training features, then applied to test features. This avoids test-data leakage.
- Both models receive the same standardized feature matrix.
- Scikit-learn's `LinearRegression` is used only as a reference implementation.
- The scratch model uses gradient descent, so small coefficient differences can remain due to finite iterations and numerical convergence.

## Results

The following values were produced by running `python main.py` with the included dataset, an 80/20 split (`random_state=42`), and the settings in the source code. Re-run locally to reproduce them.

| Experiment | Implementation | Test MSE | Test R² |
|---|---|---:|---:|
| Simple (BMI) | NumPy from scratch | 4061.825928 | 0.233350 |
| Simple (BMI) | Scikit-learn | 4061.825928 | 0.233350 |
| Multiple (10 features) | NumPy from scratch | 2899.855741 | 0.452667 |
| Multiple (10 features) | Scikit-learn | 2900.193628 | 0.452603 |

### Convergence plots

After running the project, add/commit the generated `results/simple_cost.png` and `results/multiple_cost.png` images. They show the training cost across gradient descent iterations.

## Important implementation notes

- NumPy performs all model calculations.
- No `sklearn.linear_model` function is used by the scratch implementation.
- The target is not standardized, so MSE remains in the target's original squared units.
- Only input features are standardized, using training-set statistics.
- The intercept is represented by a column of ones.
- Missing numeric feature values are filled with training-independent dataset medians before splitting; the bundled dataset has no missing values.

## References

- [NumPy documentation](https://numpy.org/doc/stable/)
- [scikit-learn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
- [scikit-learn train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [Diabetes dataset documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)

## License

This project is provided for educational use. Check the dataset provider's terms before redistributing the dataset outside this repository.

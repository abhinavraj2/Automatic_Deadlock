# OptiLab — Machine Learning Optimization Studio

OptiLab is a web application for experimenting with and comparing optimization techniques used to train machine-learning models. It combines a custom HTML/CSS/JavaScript frontend with a Python FastAPI backend.

> The repository name may remain `Automatic_Deadlock` if required by an existing GitHub URL. The application itself is named OptiLab and its subject domain is Machine Learning Optimization.

## Main capabilities

- Built-in Diabetes regression, Breast Cancer binary-classification and Iris data examples.
- CSV dataset upload and preview.
- Feature and target column selection.
- Linear Regression, Logistic Regression and a one-hidden-layer neural network.
- Seven optimization methods: Batch Gradient Descent, Stochastic Gradient Descent, Mini-batch Gradient Descent, Momentum, AdaGrad, RMSProp and Adam.
- Configurable learning rate, epochs, batch size, test split, hidden units and L2 regularization.
- Training-loss convergence chart and test metrics.
- Optimizer comparison using the same data split and model configuration.
- SQLite experiment history.
- FastAPI API documentation.

## Technology

**Frontend:** HTML5, CSS3, JavaScript, Plotly.js  
**Backend:** Python, FastAPI, Uvicorn  
**ML and numerical libraries:** NumPy, Pandas, SciPy, Scikit-learn  
**Visualization libraries:** Plotly.js, Matplotlib, Seaborn  
**Storage:** SQLite

Matplotlib, Seaborn and SciPy are included in the Python environment for further plotting and numerical-analysis extensions. The current browser charts are rendered using Plotly.js.

## Run on Windows

1. Install Python 3.10 or newer and make sure the Python launcher (`py`) is available.
2. Extract the project ZIP.
3. Double-click `run.bat`.
4. The script creates a virtual environment and installs the packages.
5. It starts the API and opens the frontend in your browser.
6. Keep the backend terminal window open while using the application.

The API documentation is available at `http://127.0.0.1:8000/docs`.

## Run manually

From the project root:

```bash
py -m venv backend/venv
```

Activate the environment and install dependencies:

```bash
# Windows PowerShell
backend\venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

Start the backend:

```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open `frontend/index.html` in a browser.

## Project structure

```text
Automatic_Deadlock_ML_Optimization/
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   ├── algorithms/optimizers.py
│   ├── services/training.py
│   └── database/db.py
├── run.bat
└── README.md
```

## How the optimizers work

- **Batch Gradient Descent:** calculates the gradient from the full training set before each update.
- **Stochastic Gradient Descent:** updates parameters using one training example at a time.
- **Mini-batch Gradient Descent:** updates parameters using a configurable subset of training examples.
- **Momentum:** maintains a moving velocity to smooth updates.
- **AdaGrad:** adapts each parameter's learning rate using accumulated squared gradients.
- **RMSProp:** uses an exponentially weighted average of squared gradients.
- **Adam:** combines moving averages of gradients and squared gradients with bias correction.

## Models and metrics

- Linear Regression uses mean squared error for training and reports R² and MAE.
- Logistic Regression supports binary classification and reports accuracy.
- The one-hidden-layer neural network currently supports regression. Logistic Regression is the supported binary-classification model.

Numeric feature columns are standardized using statistics calculated from the training split. For regression, the target is standardized for training and converted back for reported evaluation.

## Data handling notes

- CSV uploads are limited to 10 MB.
- Selected feature columns must be numeric.
- Missing or infinite rows in the selected columns are removed before splitting.
- Uploaded datasets are held in backend memory and must be uploaded again after the backend restarts.
- Experiment summaries and result payloads are stored in the SQLite database at `backend/experiments.db`.
- This is an educational project. It is not intended for medical or other high-stakes predictions.

## Validation before academic submission

Run at least the following checks:
1. Train Linear Regression on Diabetes using Adam.
2. Train Logistic Regression on Breast Cancer using SGD and Adam.
3. Compare at least two optimizers using the same model and dataset.
4. Upload a numeric CSV and train a model.
5. Confirm a completed run appears in experiment history.
6. Try invalid input such as no selected features and confirm the API returns a readable validation message.

Performance depends on the selected learning rate, model, dataset, and number of epochs. No optimizer is guaranteed to win every experiment.

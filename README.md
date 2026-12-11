
CS439 Flight Delay Prediction

This project uses real BTS flight data from January to June 2024. Python 3.13 was used for development and testing.

Installation

Install the required libraries:

python3 -m pip install -r requirements.txt

Running the Project

To reproduce model training and generate charts using the cleaned dataset:

python3 project.py --cleaned results/cleaned.csv --output reproduced

To run the project using the original datasets, place the six monthly ZIP files in the data/ folder and run:

python3 project.py --data data --output reproduced

The ZIP files do not need to be extracted. March and April filenames containing (1) are accepted.

Methodology

Data from January to April is used for training, May for validation, and June for testing.

The project compares four classification approaches:

- Majority-class baseline
- Logistic Regression
- Decision Tree
- Random Forest

Each machine learning model is evaluated using schedule-only features and enhanced features that include previous aircraft arrival delays.

Hyperparameters and classification thresholds are selected using the validation F1-score. Logistic Regression uses the liblinear solver with C values of 0.1 and 1. Decision Tree and Random Forest use maximum depths of 4 and 6. Random Forest uses 10 trees and two workers to reduce execution time.

Evaluation

Model performance is evaluated using accuracy, precision, recall, F1-score, and ROC-AUC. The project also generates exploratory charts, confusion matrices, ROC curves, and feature importance charts.

All models use the same chronological data splits. Test data is not used for model selection.

Limitations

Aircraft-history matching uses same-day arrivals and excludes ambiguous overnight records. The matching process does not establish complete aircraft rotation continuity or guarantee that aircraft assignments were available before departure.

The hyperparameter search and number of random forest trees were reduced to limit execution time.

Aircraft history improves ROC-AUC across all three models, although the Random Forest F1-score decreases slightly.

The results are based on historical flight records and do not establish causality.

The final written report is provided separately from the computational project.

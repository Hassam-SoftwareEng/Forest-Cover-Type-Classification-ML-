🌲 Forest Cover Type Classification




A machine learning project for multi-class classification of forest cover types using the Covertype dataset (UCI). This project implements Random Forest and XGBoost classifiers, visualizes feature importance, and includes hyperparameter tuning.

📂 Dataset

Source: UCI Covertype Dataset

Rows × Columns: 581,012 × 54

Target Classes: 7 forest cover types (1–7)

Features include numerical and categorical variables such as elevation, soil type, and wilderness area.

⚙️ Installation

Clone the repository:

git clone https://github.com/yourusername/forest-cover-classification.git
cd forest-cover-classification


Install dependencies:

pip install numpy matplotlib seaborn scikit-learn xgboost

🚀 Features

Random Forest Classifier

Accuracy: ~82.7%

Feature importance visualization

XGBoost Classifier

Accuracy: ~93.6%

Feature importance visualization

Hyperparameter Tuning

GridSearchCV applied to Random Forest

Best Parameters: {'max_depth': 15, 'n_estimators': 200}

📝 Usage

Run the main script:

python forest_cover_rf_xgb.py


Expected outputs:

Training logs

Accuracy & classification reports

Feature importance plots

GridSearchCV results for Random Forest

📊 Example Results

Random Forest:

Accuracy: 0.8273

Weighted F1-score: 0.82

XGBoost:

Accuracy: 0.9358

Weighted F1-score: 0.94

🛠 Future Improvements

Hyperparameter tuning for XGBoost

Cross-validation for robust evaluation

Use SHAP values for feature interpretability

Deployment as a web app/API for live predictions

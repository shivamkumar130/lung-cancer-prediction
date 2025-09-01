# Lung Cancer Survival Prediction

This project aims to build a machine learning system to predict lung cancer survival based on patient clinical data.

## Project Structure

## Dataset

The dataset contains clinical information about lung cancer patients and whether they survived. The features include:

- age: Age at diagnosis
- gender: Patient's gender
- cancer_stage: Stage of cancer at diagnosis
- family_history: Family history of cancer
- smoking_status: Smoking status
- bmi: Body Mass Index
- cholesterol_level: Cholesterol level
- hypertension: Presence of hypertension
- asthma: Presence of asthma
- cirrhosis: Presence of cirrhosis
- other_cancer: History of other cancers
- treatment_type: Type of treatment received
- treatment_duration: Duration of treatment in days
- survived: Survival outcome (0 = No, 1 = Yes)

## Installation

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Place your CSV data file in `data/raw/dataset_med.csv`

## Usage

1. Preprocess the data: `python src/data_processing.py`
2. Train the models: `python src/modeling.py`
3. Generate visualizations: `python src/visualization.py`
4. Explore the analysis in the Jupyter notebook: `notebooks/lung_cancer_analysis.ipynb`

## Results

The project achieves an accuracy of X.X% in predicting lung cancer survival using a [Best Model] classifier. The most important features for prediction are [list top features].

## License

This project is licensed under the MIT License.

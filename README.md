# Loan Eligibility Prediction

A machine learning project that predicts whether a loan application will be approved or rejected based on applicant information.

## What This Does

I built this model to predict loan approval decisions using historical data. It takes in details like income, credit history, and property location, then tells you whether the loan is likely to get approved. Pretty useful if you're trying to understand what factors actually matter in loan decisions.

## The Results

After some experimentation, I got the model working pretty well:
- **73.5% accuracy** on unseen data
- Started with a basic Decision Tree (only got 63% accuracy and was overfitting badly)
- Switched to Random Forest and added some parameter tuning
- Much better balance between training and test performance now

The model does better at predicting approved loans (80% precision) than rejected ones (60% precision), which makes sense given there are more approvals in the dataset.

## What's Inside

- `loan-prediction.ipynb` - Main notebook with all the analysis and modeling
- `Loan Eligibility Prediction.csv` - Dataset with loan applications
- Training data has info on applicants (income, dependents, credit history, etc.)

## How It Works

The pipeline I built does a few things:
1. **Data cleaning** - Dropped some columns that weren't useful (like Customer_ID)
2. **Preprocessing** - Used PowerTransformer for numeric features and OneHotEncoder for categories
3. **Model** - Random Forest classifier with 100 trees and balanced class weights

Key features that matter most:
- Credit History (huge impact)
- Total income (applicant + co-applicant)
- Loan amount and term
- Property area

## Tech Stack

Just the standard ML libraries:
- Python 3
- pandas & numpy for data handling
- scikit-learn for the models
- Jupyter for the notebook

## Running It

If you want to try it out:

```bash
# Clone the repo
git clone <your-repo-url>

# Open the notebook
jupyter notebook loan-prediction.ipynb

# Run all cells
```

Make sure you have the dataset in the same folder as the notebook.

## What I Learned

This was a good learning experience. Main takeaways:
- Decision Trees overfit really easily on small datasets
- Feature engineering matters - even simple combinations of features can help
- Class imbalance is real - had to use balanced weights to get decent results
- Sometimes simpler models (Random Forest) beat fancy ones

The model isn't perfect (73% isn't amazing), but it's decent for a first pass. Could probably improve it with more feature engineering or trying other algorithms like XGBoost.

## Future Improvements

If I come back to this, I'd try:
- Creating more engineered features (income ratios, debt-to-income, etc.)
- Better handling of missing values
- Testing other algorithms (XGBoost, LightGBM)
- Cross-validation for more robust evaluation
- Maybe getting more data if possible

## License

Feel free to use this however you want. If you make improvements, let me know!

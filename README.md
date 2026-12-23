# pm25-health-spending-child-mortality
Data and code for "Public Health Spending and the Association Between PM2.5 and Child Mortality: Global Evidence from Double and Explainable Machine Learning"
# PM2.5, public health spending and child mortality

Data and code for: Khawaja Muhammad Ali and Muhammad Farooq Shaikh,
"Public Health Spending and the Association Between PM2.5 and Child
Mortality: Global Evidence from Double and Explainable Machine Learning".

## Files
- Grossman data with HIV Mal.xlsx : country-year panel, 2000-2023
  (World Bank World Development Indicators and Worldwide Governance Indicators)
- Grossman Paper Modelling.ipynb : full analysis, cells 1 to 7

## How to run
1. Put both files in one folder.
2. In cell 1, change DATA_DIR to that folder
   (or set the environment variable GROSSMAN_DIR to it).
3. Run the cells in order. Tables and figures are written to outputs/.

Random seeds are fixed, so results reproduce exactly.
Main packages: doubleml 0.11.5, econml 0.16.0, xgboost 3.4.2,
scikit-learn 1.6.1, shap 0.48.0, lime, linearmodels. Python 3.11.

## Data source
World Bank, World Development Indicators and Worldwide Governance
Indicators (CC BY 4.0).

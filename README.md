# Investigating the Impact of Weather Factors on Machine Learning-Based PM2.5 Prediction

**CS 746 Perspectives on Data Science, Fall 2026**
Author: Dheeksha Mani 

## Overview

PM2.5 is a major air pollutant, and accurate prediction supports monitoring and warning systems. This project asks a focused question:

> Does adding air temperature improve machine learning prediction of hourly PM2.5 compared with using pollutant measurements alone?

Two feature settings are compared across three regression models:

| Setting | Features |
|---------|----------|
| **A: Pollution only** | PM10, SO2, NO2, CO, O3 |
| **B: Pollution + Temperature** | PM10, SO2, NO2, CO, O3, TEMP |

Models: Linear Regression, Decision Tree Regressor, Random Forest Regressor.
All other weather variables (wind, pressure, dew point, rain) are deliberately excluded to isolate the effect of temperature.

## Key Findings

- **Random Forest performed best** in both settings (Setting B: MAE 14.633, RMSE 23.968, R² 0.949).
- Temperature gave a **small gain only for Random Forest** (RMSE -2.6%, MAE -3.4%) and no gain for Linear Regression or Decision Tree.
- **PM10 and CO dominate** feature importance (impurity and permutation); temperature ranks low.
- An earlier random 80/20 split suggested a ~6% benefit for tree models, which shrank under chronological evaluation. This is consistent with neighbouring hours leaking between train and test in a random split (not directly tested).
- Conclusion: temperature is a **minor, model-dependent predictor** once pollutant measurements are available. Findings describe predictive association, not causation.

### Final test-set results (chronological split)

| Features | Model | MAE | RMSE | R² |
|----------|-------|-----|------|----|
| A: Pollution only | Linear Regression | 19.364 | 29.414 | 0.923 |
| A: Pollution only | Decision Tree | 16.025 | 26.534 | 0.937 |
| A: Pollution only | Random Forest | 15.143 | 24.615 | 0.946 |
| B: Pollution + Temp | Linear Regression | 19.481 | 29.391 | 0.923 |
| B: Pollution + Temp | Decision Tree | 15.906 | 26.886 | 0.936 |
| B: Pollution + Temp | Random Forest | **14.633** | **23.968** | **0.949** |

## Dataset

[UCI Beijing Multi-Site Air-Quality Data](https://doi.org/10.24432/C5RK5G) (S. Chen, 2017): hourly records from 12 Beijing monitoring stations, 1 March 2013 to 28 February 2017 (420,768 rows in total).


## Methodology

1. **Load and combine** the 12 station files into one table.
2. **Clean**: build a datetime column; linearly interpolate feature gaps of up to 6 consecutive hours within each station; never impute the target; drop rows with missing PM2.5 (393,853 rows remain).
3. **EDA**: PM2.5 distribution, correlations, monthly seasonality.
4. **Chronological split**: 80% train / 10% validation / 10% test (test set lies in the future of the training data). Both settings use identical rows.
5. **Tuning**: random search on the validation set (lowest RMSE), separately per setting. Linear Regression has no hyperparameters.
6. **Final evaluation**: refit on train + validation, evaluate once on the test set using MAE, RMSE and R².
7. **Analysis**: impurity and permutation feature importance, plus a robustness check with extreme PM2.5 hours (above the IQR fence of 247.5 µg/m³) removed.

Selected hyperparameters (same for A and B):

| Model | Selected |
|-------|----------|
| Decision Tree | `max_depth=12`, `min_samples_leaf=20` |
| Random Forest | `n_estimators=100`, `max_depth=15`, `min_samples_leaf=3`, `max_features=0.5` |

A fixed random seed (`42`) is used throughout.

## Repository Structure

```
pds_project/
├── pm25_project.ipynb     
├── requirements.txt       
├── README.md
├── Data/                  
├── results/               
└── figures/               
```



### Prerequisites

- Python 3.9 or newer
- CPU only is sufficient (no GPU or cloud resources needed)

### Installation

```bash
git clone<repository link>
cd pds_project
Install required libraries
pip install -r requirements.txt
```
open jupyter and run all cells

### Get the data

1. Download the dataset from the [UCI repository](https://doi.org/10.24432/C5RK5G).
2. Extract the 12 station files (`PRSA_Data_<Station>_20130301-20170228.csv`) into a folder named `Data` in the project root.

The notebook finds them with the pattern `Data/**/PRSA_Data_*.csv`, so subfolders are fine.

### Run

```bash
jupyter lab
```

Open `pm25_project.ipynb` and **run all cells in order**.

## Runtime Notes

- Hyperparameter search took about 6.5 minutes (Setting A) and 7.3 minutes (Setting B) on a personal Windows laptop (CPU only).
- Search size is controlled by `N_ITER_DT` and `N_ITER_RF`. The final numbers use `15` and `12`. Lower them (e.g. `5` and `4`) for a faster, approximate run.

## Limitations

- Single city, four years of data; results may not generalise elsewhere.
- Each configuration was evaluated once on a single test period (October to February only).
- Interpolated values are estimates; stations and periods with more outages are somewhat under-represented.
- The task estimates PM2.5 from same-hour pollutants. It is **not a forecast** and does not use past PM2.5 values.

## Future Work

- Other weather variables (wind, dew point, pressure) and their interaction with season
- Gradient boosting models and SHAP explainability
- Log-transformed PM2.5 targets to reduce the influence of extreme values
- Repeating the study on other cities

## References

1. S. Chen, "Beijing Multi-Site Air-Quality Data," UCI Machine Learning Repository, 2017. https://doi.org/10.24432/C5RK5G
2. S. Zhang et al., "Cautionary tales on air-quality improvement in Beijing," *Proc. R. Soc. A*, vol. 473, no. 2205, 2017.
3. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825-2830, 2011.
4. L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5-32, 2001.
5. J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *J. Mach. Learn. Res.*, vol. 13, pp. 281-305, 2012.

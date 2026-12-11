# ML-PhyTAO PFT retrieval model
ML-PhyTAO retrieval model for phytoplankton functional groups (PFTs) in the Fram Strait
# 1. Overview
ML-PhyTAO provides a machine-learning-based approach for estimating phytoplankton functional types (PFTs) from satellite-derived ocean colour and environmental observations.
The application framework uses independently trained Extreme Gradient Boosting (XGBoost) regression models to retrieve total chlorophyll-a (TChla) and seven phytoplankton groups from multi-source satellite and environmental input variables. The models are applied to gridded satellite observations to generate spatially and temporally resolved PFT products.
# 2. Input Data and Predictor Variables
The prediction models use 11 input features representing ocean-colour optical properties and environmental conditions:
- Ocean colour and optical variables
- Remote sensing reflectance (Rrs) at 412, 443, 490, 555 and 670 nm
- Colored dissolved matter (CDM)
- Secchi disk depth (ZSD)
- Diffuse attenuation coefficient at 490 nm (KD490)
- Environmental variables
- Sea surface temperature (SST).
- Sea surface salinity (SSS).
- Day-of-year (DOY), represented by its cosine transformation to account for seasonal variability.
The input variables are collocated and harmonized onto a common spatial and temporal grid before model application. Data preprocessing includes quality control, handling of missing values, and feature normalization using the same scaling limits and procedures as those adopted during model training.

# 3. Model Architecture and Prediction
Eight independently trained XGBoost regression models are used to estimate:
- Total chlorophyll-a (TChla)
- Diatoms Chla
- Dinoflagellates Chla
- Green algae Chla
- Haptophytes Chla
- Prokaryotes Chla
- Cryptophytes Chla
- Chrysophytes Chla

Each model receives the same set of predictor variables and independently estimates the corresponding chlorophyll-a concentration associated with the target group.

The trained models are stored as serialized Joblib files and loaded during the application process. Predictions are generated for valid grid cells where the required input features are available.

Model outputs are transformed back to their original concentration scale following the inverse normalization procedure used during training. Predictions are subsequently assembled into spatially and temporally consistent gridded datasets.

# 4. Uncertainty Estimation

Uncertainty estimation is incorporated into the application workflow to characterize the propagation of input uncertainties into the model-derived PFT estimates.

Monte Carlo simulations are used to propagate uncertainties in satellite-derived remote-sensing reflectance and other relevant input variables through the prediction models. Multiple realizations of the input feature vectors are generated based on their associated uncertainties, and the resulting predictions are used to characterize the uncertainty of the estimated PFT concentrations.

Where applicable, cross-validation ensemble models are used to assess prediction variability associated with model training and to complement the uncertainty estimation.

# 5. Output Products

The application produces gridded estimates of TChla and the seven PFT groups, together with associated uncertainty information where available.

The output products are stored in NetCDF format, retaining spatial coordinates, temporal information and relevant variable metadata. They can be used for subsequent analyses of phytoplankton community composition, spatial distribution, seasonal dynamics and long-term changes in the Arctic Ocean.

# 6. Reproducibility

The repository provides the scripts, supporting Python modules and trained model files required to reproduce the model application workflow. Users should prepare the input datasets according to the specified variable definitions, spatial and temporal resolution, and preprocessing requirements.

The original training configuration and preprocessing procedures must be maintained when applying the models to new datasets to ensure consistency between model training and prediction.
# 7. Repository Contents
- models/ – Trained machine-learning models.
- scripts/ – Main application scripts.
- environment/ – Software dependencies.
- docs/ – Model documentation and application guidelines.

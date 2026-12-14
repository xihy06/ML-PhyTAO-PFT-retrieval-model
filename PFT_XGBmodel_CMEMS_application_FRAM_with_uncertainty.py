#!/usr/bin/env python
# coding: utf-8

# In[4]:


import os
import numpy as np
import xarray as xr
from netCDF4 import Dataset
from joblib import load
import glob
import time as tm
# --------------------------------------------------
# 1. Load models
# --------------------------------------------------
path_mod = "/Users/hxi/Documents/Projects/ML-PhyTAO/ML_training_5Rrs_reducedVar/XGB/OC_SSTSSS_nolatlon_11vars_uncertainty/models_xgb/"

varnames = ["TChla","Diatom","Dino","Hapto","GA","Proka","Chryso","Crypto"]
# load whole models
model_files = [
    "TChla.joblib","Diatom.joblib","Dino.joblib","Hapto.joblib",
    "GA.joblib","Proka.joblib","Chryso.joblib","Crypto.joblib"
]

models = [load(os.path.join(path_mod,f)) for f in model_files]

#Load CV ensembles instead of single models
ensemble_models = {}
for v in varnames:
    files = sorted(glob.glob(os.path.join(path_mod, f"{v}_cv*.joblib")))
    ensemble_models[v] = [load(f) for f in files]

# --------------------------------------------------
# 2. Paths
# --------------------------------------------------
path_input = "/Users/hxi/Documents/Projects/ML-PhyTAO/ML-PhyTAO_CMEMS_data_Fram/"
path_output = "/Users/hxi/Documents/Projects/ML-PhyTAO/XGB_predictions_yearly_ensemble_11vars_uncertainty/"
os.makedirs(path_output,exist_ok=True)

# --------------------------------------------------
# 3. Load long datasets lazily
# --------------------------------------------------
CDM   = xr.open_dataset(path_input+"cmems_obs-oc_glo_bgc-optics_my_l3-multi-4km_P1D_CDM_19.98W-14.98E_75.02N-84.98N_1998-01-01-2025-12-31.nc",chunks={"time":30})["CDM"]
ZSD   = xr.open_dataset(path_input+"cmems_obs-oc_glo_bgc-transp_my_l3-multi-4km_P1D_KD490-flags-ZSD_19.98W-14.98E_75.02N-84.98N_1998-01-01-2025-12-31.nc",chunks={"time":30})["ZSD"]
KD490 = xr.open_dataset(path_input+"cmems_obs-oc_glo_bgc-transp_my_l3-multi-4km_P1D_KD490-flags-ZSD_19.98W-14.98E_75.02N-84.98N_1998-01-01-2025-12-31.nc",chunks={"time":30})["KD490"]
SST   = xr.open_dataset(path_input+"Merged_REP_NRT_METOFFICE-GLO-SST-L4-OBS-SST_analysed_sst_19.98W-14.98E_75.03N-84.97N_1998-01-01-2025-12-31_resampled_all_new.nc",chunks={"time":30})["analysed_sst"]
SSS   = xr.open_dataset(path_input+"cmems_mod_glo_phy_my_0.083deg_P1D-m_so-mlotst_20.00W-15.00E_75.00N-85.00N_0.49m_1998-01-01-2025-12-23_resampled_new.nc",chunks={"time":30})["so"]

# --------------------------------------------------
# 4. Normalization limits
# --------------------------------------------------
lim_rrs=[0.0001,0.1]
lim_cdm=[-3,1]
lim_zsd=[1,100]
lim_kd=[-2,np.log10(2)]
lim_SST=[-2,25]
lim_SSS=[20,36]


# Define Rrs relative uncertainties
rrs_rel_err = np.array([0.1239, 0.1179, 0.12, 0.142, 0.551])

# --------------------------------------------------
# Monte Carlo function (fast version)
# --------------------------------------------------
def mc_predict_fast(model, X_mean, X_sd, n_mc=50):

    n_samples, n_features = X_mean.shape

    noise = np.random.normal(
        0, 1, size=(n_mc, n_samples, n_features)
    )

    X_mc = X_mean[None,:,:] + noise * X_sd[None,:,:]
    X_mc = X_mc.reshape(-1, n_features)

    pred_mc = model.predict(X_mc)
    pred_mc = pred_mc.reshape(n_mc, n_samples)

    mu = pred_mc.mean(axis=0)
    sigma = pred_mc.std(axis=0)

    return mu, sigma

# --------------------------------------------------
# 5. Process year by year
# --------------------------------------------------
years=range(2020,2026)

for yr in years:
    #t0_year = time.time()
    print("Processing year:",yr)

    files = sorted(glob.glob(path_input + f"*reflectance*_{yr}*.nc"))
    ds_rrs = xr.open_dataset(files[0])   # open first file
  #  ds_rrs=xr.open_dataset(path_input+f"*reflectance*_{yr}*.nc")

        # limit 2025 to Dec 23 as no data available after this date
    if yr == 2025:
        ds_rrs = ds_rrs.sel(time=slice(None, "2025-12-23"))

    lon=ds_rrs.longitude.values
    lat=ds_rrs.latitude.values
    time_arr=ds_rrs.time.values

    ny=len(lat)
    nx=len(lon)
    nt=len(time_arr)

    # select same year
    CDM_y=CDM.sel(time=str(yr))
    ZSD_y=ZSD.sel(time=str(yr))
    KD490_y=KD490.sel(time=str(yr))
    SST_y=SST.sel(time=str(yr))
    SSS_y=SSS.sel(time=str(yr))
    # limit 2025 datasets
    if yr == 2025:
        CDM_y = CDM_y.sel(time=slice(None, "2025-12-23"))
        ZSD_y = ZSD_y.sel(time=slice(None, "2025-12-23"))
        KD490_y = KD490_y.sel(time=slice(None, "2025-12-23"))
        SST_y = SST_y.sel(time=slice(None, "2025-12-23"))
        SSS_y = SSS_y.sel(time=slice(None, "2025-12-23"))

    # output array
    PFT=np.full((8,nt,ny,nx),np.nan,dtype=np.float32)

    # PFT_sigma_model = np.full((8,nt,ny,nx),np.nan,dtype=np.float32)
    # PFT_sigma_input = np.full((8,nt,ny,nx),np.nan,dtype=np.float32)
    PFT_sigma_total = np.full((8,nt,ny,nx),np.nan,dtype=np.float32)
    PFT_sigma_rel = np.full((8,nt,ny,nx),np.nan,dtype=np.float32)

    for t in range(nt):
        t0_day = tm.time()
        #print(f" day {t+1}/{nt}")

        # DOY cosine
        doy=xr.DataArray(time_arr[t]).dt.dayofyear.values
        doy_cos=np.cos(np.deg2rad(doy))

        # load daily slices
        RRS412=ds_rrs["RRS412"].isel(time=t).values
        RRS443=ds_rrs["RRS443"].isel(time=t).values
        RRS490=ds_rrs["RRS490"].isel(time=t).values
        RRS555=ds_rrs["RRS555"].isel(time=t).values
        RRS670=ds_rrs["RRS670"].isel(time=t).values

        CDM_t=CDM_y.isel(time=t).values
        ZSD_t=ZSD_y.isel(time=t).values
        KD490_t=KD490_y.isel(time=t).values
        SST_t=SST_y.isel(time=t).values
        SSS_t=SSS_y.isel(time=t).values

        doy_mat=np.full((ny,nx),doy_cos)

        # feature stack
        X=[
        doy_mat,
        (RRS412-lim_rrs[0])/(lim_rrs[1]-lim_rrs[0]),
        (RRS443-lim_rrs[0])/(lim_rrs[1]-lim_rrs[0]),
        (RRS490-lim_rrs[0])/(lim_rrs[1]-lim_rrs[0]),
        (RRS555-lim_rrs[0])/(lim_rrs[1]-lim_rrs[0]),
        (RRS670-lim_rrs[0])/(lim_rrs[1]-lim_rrs[0]),
        (np.log10(CDM_t)-lim_cdm[0])/(lim_cdm[1]-lim_cdm[0]),
        (ZSD_t-lim_zsd[0])/(lim_zsd[1]-lim_zsd[0]),
        (np.log10(KD490_t)-lim_kd[0])/(lim_kd[1]-lim_kd[0]),
        ((SST_t-273.15)-lim_SST[0])/(lim_SST[1]-lim_SST[0]),
        (SSS_t-lim_SSS[0])/(lim_SSS[1]-lim_SSS[0])
        ]

        X=np.stack([v.ravel() for v in X],axis=1)

        mask=np.any(np.isnan(X),axis=1)

        # Stack raw RRS
        RRS_raw = np.stack([RRS412, RRS443, RRS490, RRS555, RRS670], axis=-1)
        # Absolute std
        RRS_sd = rrs_rel_err * np.abs(RRS_raw)
        # Normalize std
        RRS_sd_norm = RRS_sd / (lim_rrs[1] - lim_rrs[0])
        # Build full feature std (others = 0)
        Norm_Xsd = np.zeros_like(X)
        Norm_Xsd[:,1:6] = RRS_sd_norm.reshape(-1,5)   # NOTE indices corrected

        sigma_input_all = []

        for k, model in enumerate(models):
            _, sigma_input = mc_predict_fast(model, X, Norm_Xsd, n_mc=30)
            sigma_input_all.append(sigma_input)

        sigma_input_all = np.array(sigma_input_all)  # shape (8, n_pixels)

#---------- 5 fold CV models as ensemble and take final mean for predition                    
        for k, v in enumerate(varnames):

            # ----------------------------
            # Models
            # ----------------------------
            cv_models = ensemble_models[v]
            #full_model = models[k]

            # ----------------------------
            # CV ensemble prediction and model uncertainty
            # ----------------------------
            preds = np.vstack([m.predict(X) for m in cv_models])

            y_mean = preds.mean(axis=0)
            sigma_model = preds.std(axis=0)

            # ----------------------------
            # Input uncertainty (MC on full model)
            # ----------------------------

            # _, sigma_input = mc_predict_fast(
            #     full_model,
            #     X,
            #     Norm_Xsd,
            #     n_mc=50
            # )
            sigma_input = sigma_input_all[k]

            # ----------------------------
            # Combine uncertainties (model+input)
            # ----------------------------
            sigma_total_ms = np.sqrt(
                sigma_model**2 + sigma_input**2
            )

            # ----------------------------
            # Transform back (log → linear)
            # ----------------------------
            y_pred = 10**(y_mean*5 - 3)

            # Propagate uncertainty through transform
            ln10 = np.log(10)
            sigma_total = y_pred * ln10 * 5 * sigma_total_ms
            # sigma_model = y_pred * ln10 * 5 * sigma_model
            # sigma_input = y_pred * ln10 * 5 * sigma_input
            sigma_total_rel = ln10 * 5 * sigma_total_ms * 100

            # ----------------------------
            # Mask
            # ----------------------------
            y_pred[mask] = np.nan
            # sigma_model[mask] = np.nan
            # sigma_input[mask] = np.nan
            sigma_total[mask] = np.nan
            sigma_total_rel[mask] = np.nan
            # ----------------------------
            # Store
            # ----------------------------
            PFT[k,t,:,:] = y_pred.reshape(ny,nx)
            # PFT_sigma_model[k,t,:,:] = sigma_model.reshape(ny,nx)
            # PFT_sigma_input[k,t,:,:] = sigma_input.reshape(ny,nx)
            PFT_sigma_total[k,t,:,:] = sigma_total.reshape(ny,nx)
            PFT_sigma_rel[k,t,:,:] = sigma_total_rel.reshape(ny,nx)

        # runtime for each day    
        dt = tm.time() - t0_day
        if t % 10 == 0:
            print(f"  Day {t+1:03d}/{nt} | {dt:5.2f}s")            

    # --------------------------------------------------
    # Save yearly output
    # --------------------------------------------------
    outfile=path_output+f"PFTpred_{yr}.nc"

    with Dataset(outfile, "w") as ds:

        # ----------------------------
        # Dimensions
        # ----------------------------
        ds.createDimension("lon", nx)
        ds.createDimension("lat", ny)
        ds.createDimension("time", nt)

        # ----------------------------
        # Coordinates
        # ----------------------------
        lon_var = ds.createVariable("lon", "f4", ("lon",))
        lat_var = ds.createVariable("lat", "f4", ("lat",))
        time_var = ds.createVariable("time", "f8", ("time",))

        lon_var[:] = lon
        lat_var[:] = lat
        time_var[:] = time_arr

        # Metadata for coordinates
        lon_var.units = "degrees_east"
        lon_var.long_name = "longitude"

        lat_var.units = "degrees_north"
        lat_var.long_name = "latitude"

        time_var.units = "days of the year"
        time_var.long_name = "time"

        # ----------------------------
        # Variables
        # ----------------------------
        for k, vname in enumerate(varnames):

            # --- Prediction ---
            var = ds.createVariable(
                vname, "f4", ("time", "lat", "lon"), zlib=True, complevel=4
            )
            var[:] = PFT[k]

            var.long_name = f"{vname} concentration"
            var.units = "mg m-3"   # adjust if needed
            var.description = "Predicted using ML-PhyTAO XGBoost ensemble"

            # --- Absolute uncertainty ---
            v3 = ds.createVariable(
                vname + "_sigma_total",
                "f4",
                ("time", "lat", "lon"),
                zlib=True,
                complevel=4
            )
            v3[:] = PFT_sigma_total[k]

            v3.long_name = f"{vname} total uncertainty"
            v3.units = "mg m-3"
            v3.description = (
                "Total uncertainty combining model ensemble spread and "
                "propagated RRS input uncertainty"
            )

            # --- Relative uncertainty ---
            v4 = ds.createVariable(
                vname + "_sigma_total_rel",
                "f4",
                ("time", "lat", "lon"),
                zlib=True,
                complevel=4
            )
            v4[:] = PFT_sigma_rel[k]

            v4.long_name = f"{vname} relative uncertainty"
            v4.units = "%"
            v4.description = (
                "Relative uncertainty (%) derived from model-space uncertainty "
                "after log-to-linear transformation"
            )

        # ----------------------------
        # Global attributes
        # ----------------------------
        ds.title = "Phytoplankton Functional Types (PFT) Predictions with Uncertainty"
        ds.institution = "Alfred Wegener Institute"
        ds.source = "ML-PhyTAO XGBoost machine learning model"
        #ds.history = "Generated on " + str(np.datetime64('now'))
        ds.references = "Based on CMEMS input data and ML-PhyTAO framework"
        ds.comment = (
            "Uncertainty includes model (ensemble spread) and input (RRS Monte Carlo). "
            "Relative uncertainty expressed as percentage."
        )


# In[ ]:





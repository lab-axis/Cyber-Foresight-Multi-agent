# B-MTGNN
This directory contains the PyTorch implementation of B-MTGNN, the Bayesian forecasting model used in the paper **"Connecting Long-Horizon Cyber Foresight to Decision Support through Evidence-Bounded Multi-Agent Reasoning"**. 
The model was introduced by Almahmoud et al. in ["Forecasting cyber threats and pertinent mitigation technologies"](https://doi.org/10.1016/j.techfore.2024.123836) ([original repository](https://github.com/zaidalmahmoud/Cyber-trend-forecasting)). 
Here, its hyper-parameters were selected again on monthly data from July 2011 to December 2024. 
The model forecasts the graph of cyber-attacks and pertinent technologies 3 years in advance, 
while extending the **MTGNN** model. 
The graph includes 26 rapidly increasing and emerging attacks and 98 pertinent technologies, 
each represented by a single node. The value of the node represents the trend. 
The network receives 142 monthly series: the number of incidents (NoI) of 16 attacks, the publication activity of the 26 attacks and of the 98 technologies, the posts about wars and political conflicts (ACA) and the public holidays (PH).

In our extension for the model, we employ the Bayesian approach to capture epistemic uncertainty. 
Specifically, we employ the Monte Carlo dropout method where the use of dropout neurons during inference provides a Bayesian approximation of the deep Gaussian processes. 
Therefore, during the prediction phase, the trained model runs multiple times, which results in a distribution of prediction (representing the uncertainty) rather than a single point.

## Requirements
The model is implemented using Python3 with dependencies specified in requirements.txt

## Data Smoothing
All data files used by the model including the graph adjacency file can be found in the directory called **data**.

The file **smoothing.py** performs double exponential smoothing on the data (**data.txt**) and produces the file **sm_data.csv**. 
The model scripts read the same values from the tab-separated file **sm_data.txt**. 
These files hold the 138 months of the original study (July 2011 to December 2022). The 162-month input of the released forecasts is described under [Forecast Evaluation](#forecast-evaluation).

## Hyper-parameter Optimisation
The hyper-parameter optimisation is performed in the file **train_test.py**. 
This script performs random search to produce the optimal set of hyper-parameters. 
These hyper-parameters are finally saved as an output in the file called **hp.txt**, which is in the directory **model/Bayesian**. 
The output also includes validation and testing results when using the optimal set of hyper-parameters. 
These results include plots for the predicted curves against the actual curves. 
These are saved in the directories called **Validation** and **Testing** within the directory **model/Bayesian**. 
For the evaluation, 2 metrics are used namely the Root Relative Squared Error (RSE) and the Relative Absolute Error (RAE). 
These metrics are saved in the same directories (Validation and Testing), and the average values of these metrics across the 142 series are also displayed on the console as a final output. 

Below is an example for the model testing results, where the forecasts of the Malware and DDoS nodes are tested. The Relative Absolute Errors (RAE) are 0.47 for Malware and 0.57 for DDoS.
<p align="center">
<img src="./model/Bayesian/Testing/Malware_Testing.png" width="49%" height="auto" style="object-fit: cover;">
<img src="./model/Bayesian/Testing/DDoS_Testing.png" width="49%" height="auto" style="object-fit: cover;">
</p>

## Operational Model
The script in the file **train.py** trains the final model on the full data using the optimal hyper-parameters stored in the file **hp.txt**. 
The output is the operational model called **o_model.pt**, which can be used to forecast the graph up to 3 years in advance. 
The operational model is saved in the directory **model/Bayesian**. 

The forecasts released with this study were generated from **o_model.safetensors** in the same directory. It has the configuration selected by the hyper-parameter search (**hp.txt**) and was trained on the training period only (targets up to February 2017), not on the full data.

## Future Forecast
The script in the file **forecast.py** uses the operational model **o_model.pt** in the directory **model/Bayesian** to produce 3 years forecast for the trend of cyber-attacks and the pertinent technologies (graph). 
The results include numerical forecasts of each node, stored in the directory **model/Bayesian/forecast/data**. 
In addition, a plot for the trend of each attack along with its pertinent technologies, highlighting a projected future gap based on the forecast is provided in the directory **model/Bayesian/forecast/plots**. 
Within these plots, the gap is highlighted in a distinct colour. 
The numerical forecast for these gaps is also produced in the directory **model/Bayesian/forecast/gap** in a csv format, where each file contains the future gaps of a single attack with respect to its pertinent technologies. 

The stored results are the forecasts for 2025 to 2027. 
The scripts **train.py**, **forecast.py** and **pt_plots.py** keep the default files of the original study (**o_model.pt** and **data/sm_data.txt**). With these defaults, the last two produce forecasts for 2023 to 2025 and write them to the same directories.

Additionally, the script in the file **pt_plots.py** produces plots for the past and future data of each pertinent technology separately, which can be useful for the purpose of visualisation and producing a unified trend cycle. 
These plots are saved in the directory **model/Bayesian/forecast/pt_plots**.

Below is an example for the past and predicted future data for the Malware and DDoS attacks along with their pertinent technologies, with the gaps highlighted in distinct colours.
<p align="center">
<img src="./model/Bayesian/forecast/plots/Malware.png" width="50.8%" height="auto" style="object-fit: cover;">
<img src="./model/Bayesian/forecast/plots/DDoS.png" width="48.1%" height="auto" style="object-fit: cover;">
</p>

## Gap Quantification
For every relation of the graph, the gap is the forecast activity of the attack minus that of the pertinent technology. 
Both series are divided by the largest monthly value of the input data (2,326), smoothed exponentially (factor 0.1) and averaged by year, so that a gap of 0.01 corresponds to about 23 publications per month. 
The files in **model/Bayesian/forecast/gap** contain the gaps of 2025, 2026 and 2027 for the 163 of the 303 relations in which the forecast activity of the technology remains below that of the attack, sorted from the smallest to the largest gap. 

The bar charts below show the **five smallest gaps** for Malware and DDoS, that is, the technologies whose forecast activity is closest to that of the attack. 
**A higher gap value indicates a wider divergence** between the publication activity on the attack and on the technology. 
The gaps describe the indexed research record; they do not measure the deployment or the effectiveness of a technology. 
<p align="center">
<img src="../figure/figure_Malware.png" width="49%" height="auto" style="object-fit: cover;">
<img src="../figure/figure_DDoS.png" width="49%" height="auto" style="object-fit: cover;">
</p>

## Forecast Evaluation
The scripts below evaluate the released forecasts. Run them in this directory. The first three need only NumPy and finish within about a minute.

| Script | Purpose | Output in **model/Bayesian** |
|---|---|---|
| **rolling_origin_evaluation.py** | Coverage, width and interval score of the released bands and of calibrated predictive intervals at 95 monthly forecast origins; error against the last observed value; coverage of the monthly counts before smoothing; agreement of direction and of gaps; intervals of the forecasts supplied to the agents | `rolling_origin/evaluation.json` |
| **single_origin_calibration.py** | Calibration of the December 2022 forecasts of the original B-MTGNN study on the 25 months observed afterwards | `december_2022_origin/calibration.json` |
| **gap_intervals.py** | Mean gaps and slopes of the reported Threat-PMT relations, with 95% intervals from 500 dropout passes | `rolling_origin/gap_intervals.json` |
| **rolling_origin_forecasts.py** (PyTorch) | Regenerates the stored forecasts and dropout passes from the released checkpoint, reports errors in the test window and re-estimates the network at 16 origins | `rolling_origin/*.npz`, `test_errors.json`, `refit_errors_*.json` |

At every origin, the input is scaled with data available at that origin, and the multiplier of a calibrated interval is chosen only from outcomes observed by then. All origins follow the last training target of the released checkpoint.

Inputs:
- The model input (162 months from July 2011 to December 2024, 142 series) is read from the released forecast files in **model/Bayesian/forecast/data**, which store the history of each series. It equals the first 162 months of **Data_Preparation/Smoothed_CyberTrend_Forecasting_All.csv**.
- **o_model.safetensors** is the checkpoint that generated these forecasts. The file **o_model.pt** and the 138-month table **data/sm_data.txt** belong to the original B-MTGNN study.
- **december_2022_origin/forecasts** holds 16 forecast files of that study, copied from its [repository](https://github.com/zaidalmahmoud/Cyber-trend-forecasting/tree/9055ddd8ef9dfc23592e3daa22ddfa8d1c62f231/B-MTGNN/model/Bayesian/forecast/data) (MIT license).
- The 500 passes in **rolling_origin/december_2024_joint_passes.npz** are a new draw from the checkpoint. The intervals computed from them differ from the reported ones by at most 0.003 (mean gap) and 0.002 (slope).

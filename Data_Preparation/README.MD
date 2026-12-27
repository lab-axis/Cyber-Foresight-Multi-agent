# Data Preparation Overview
This directory contains the Python scripts for building the features of our 
dataset, the resulting monthly tables, and the script **data_preparation.py**, 
which smooths and normalises them. The features include monthly records for the 
following:

1. The number of cyber-attack incidents in each country for each attack type (NoI)<br>
2. The number of publications on each attack type in Elsevier's Scopus database (A_NoP)<br>
3. The number of publications on each Pertinent Technology (PT) in Elsevier's Scopus database (PT_NoP)<br>
4. The number of reddit posts about wars and political conflicts related to each country (ACA)<br>
5. The number of public holidays in each country (PH)<br>

The original B-MTGNN study used the number of mentions in Elsevier abstracts 
(A_NoM, PT_NoM) instead of the number of publications. The scripts for both 
counts are included.

## Hackmageddon Attacks
This directory contains the scripts **NoI_daily.py** and **NoI_monthly.py**, 
which extract the feature **NoI**. The script in the file **NoI_daily.py** 
reads **Hackmageddon** dataset in the file 
**Hackmageddon.csv**, and transforms textual Hackmageddon data to numerical 
format by counting the number of incidents (NoI) for each attack type and for 
each country. The output is the daily NoI between July 2011 and December 2022. 
The output is saved to the file **NoI_daily.csv**. The script in the file 
**NoI_monthly.py** reads the daily NoI in the file **NoI_daily.csv** and 
transforms it to the monthly NoI. The output is saved to the file 
**NoI_monthly.csv**.

The files **NoI_daily_v2.csv** and **NoI_monthly_v2.csv** extend these counts to 
the incidents recorded up to January 2025 and are the source of the NoI columns 
of the dataset. Their rows continue to December 2025 and are zero after January 
2025.

## Elsevier Attacks
This directory contains the scripts **A_NoP.py** and **A_NoM.py**, which use the 
Elsevier API. The input to each script is the list of attack types hardcoded at 
the beginning of the script (please see the script for the detailed format), and 
the period is set in the script. 

The script **A_NoP.py** extracts the feature **A_NoP**, the monthly number of 
Scopus publications that contain the attack type in the title, abstract or 
keywords. The file **A_NoPs.csv** holds these counts for 51 attack types between 
July 2011 and June 2025 and is the source of the A_NoP columns of the dataset. 

The script **A_NoM.py** extracts the feature **A_NoM**, the monthly mentions of 
each attack type in Elsevier research abstracts. The output is saved to the file 
**Attacks_NoM.txt**, where each column in the file corresponds to a single attack 
type, according to the order provided, and each row corresponds to the month 
starting from July 2011.

## Elsevier PTs
This directory contains the scripts **PT_NoP.py** and **PT_NoM.py**, which use the 
Elsevier API. The input to each script is the list of PTs hardcoded at the 
beginning of the script (please see the script for the detailed format), and the 
period is set in the script. 

The script **PT_NoP.py** extracts the feature **PT_NoP**, the monthly number of 
Scopus publications that contain both the PT and a security term in the title, 
abstract or keywords. The file **PT_NoPs.csv** holds these counts for 118 PTs 
between July 2011 and June 2025 and is the source of the PT_NoP columns of the 
dataset. 

The script **PT_NoM.py** extracts the feature **PT_NoM**, the monthly mentions of 
each PT in Elsevier research abstracts. The output is saved to the file 
**PTs_NoM.txt**, where each column in the file corresponds to a single PT, 
according to the order provided, and each row corresponds to the month starting 
from July 2011.

## Google Trends
This directory contains the script **trends.py**, which looks for the number of 
google searches for keywords related to war per country and per month. The 
output dataset **trends_war.csv** (July 2011 to March 2025) was not used any 
further as Google Trends API has strict rate limits and returns no data for 
North Korea.

## Twitter Tweets
This directory contains the script **ACA.py**, which extracts the feature 
**ACA** using Twitter API. The script in the file **ACA.py** counts for each 
country the number of tweets about wars and political conflicts related to 
that country. The output is the monthly count of these tweets for each country 
in the period between July 2011 and December 2022. The output is saved to the 
file **ACA.csv**, which is not included here. The output dataset is no longer 
useful for the updated version as Twitter API is not free anymore.

## Reddit Posts
This directory contains the script **reddit.py**, which outputs 
**RedditData.csv** (July 2011 to May 2025) using Reddit API. The script counts 
the number of posts about wars and political conflicts per country. The output is 
similar to Twitter but at a smaller scale. The resultant dataset is used to 
replace Twitter data. The files **RedditWarConflicts.csv** and 
**RedditWarConflicts_V2.csv** hold two other counts that are not part of the 
dataset.

## Python Holidays
This directory contains the script **public_holidays.py**, which extracts the 
feature **PH** using the Python Holidays package. This script produces the csv 
file **PH.csv** with the monthly number of public holidays in 36 countries. The 
stored file **PH.csv** ends in December 2022. The file **PH_v2.csv** covers July 
2011 to March 2025 and is the source of the holiday columns of the dataset. 
Holidays package version: 0.13.

## Dataset Tables
The features are merged into two monthly tables for July 2011 to January 2025 
(163 rows):

- **Cyber_Trend_Forecasting_All.csv**: 1,231 features with all 118 PTs. The same 
table is provided as **Dataset/CT-0711-0125.csv**.
- **Cyber_Trend_Forecasting.csv**: 1,211 features with the 98 PTs of the graph.

The script **data_preparation.py** applies double exponential smoothing (0.1, 
0.3) to every column of these tables and saves the results as 
**Smoothed_CyberTrend_Forecasting_All.csv** and 
**Smoothed_CyberTrend_Forecasting.csv**. It then divides each smoothed column by 
its largest absolute value and saves **Norm_CyberTrend_Forecasting_All.csv** and 
**Norm_CyberTrend_Forecasting.csv**. The released B-MTGNN forecasts use the first 
162 months (July 2011 to December 2024) of 
**Smoothed_CyberTrend_Forecasting_All.csv**.

## Operational Indicators
This directory contains five extracts of external statistics and the script 
**indicator_analysis.py**, which compares them with the monthly publication 
counts in **Elsevier_PTs/PT_NoPs.csv** and with the incident counts of the 
dataset. The extracts are not model features. The output is saved to the file 
**indicator_analysis.json**. The script uses only the Python standard library 
(version 3.10 or later).

- **chrome_https_weekly_2016_2024.csv**: weekly share of Chrome page loads 
served over HTTPS on five platforms, as mirrored on the 
[Let's Encrypt statistics page](https://letsencrypt.org/stats/).
- **http_archive_https_mobile.csv**: HTTPS home pages and all home pages in the 
HTTP Archive mobile crawls of June 2022 and June 2024, from the Web Almanac 
[2022](https://almanac.httparchive.org/en/2022/security#fig-2) and 
[2024](https://almanac.httparchive.org/en/2024/security#fig-2).
- **uk_business_controls.csv**: percentage of businesses reporting a control in 
the UK Cyber Security Breaches Survey, with edition, figure, base and address. 
Access control is matched to restrictions on administrator rights, multi-factor 
authentication to two-factor requirements, patch management to a 14-day update 
policy, password policy to strong passwords, and VPN to remote staff access.
- **eurostat_security_measures.csv**: percentage of enterprises using ten 
security measures in 2019, 2022 and 2024 (Eurostat dataset 
[isoc_cisce_ra](https://doi.org/10.2908/ISOC_CISCE_RA), EU-27, at least ten 
persons employed, all surveyed activities without the financial sector, updated 
15 June 2026).
- **github_repository_counts.csv**: public GitHub repositories created in 2019 
and 2024 that match the first phrase of each PT query, collected on 22 December 
2026 with the script **github_repository_counts.py**. Later runs can return 
other counts.


## Publication Counts
This directory contains yearly publication counts for 2021-2024 of six 
mitigation technologies and three threats, collected from the 
[Crossref REST API](https://api.crossref.org) on 24 December 2026 with the 
script **crossref_title_counts.py**. The counts are not model features. They 
are used by the Stage 7 modules **publication_trend_correction** and 
**empirical_trend_evidence**.

- **access_control.json** and the other JSON files: for one term, the counts of 
the original query (**loose**), which also returns works with only one word of 
the term, and the counts of works whose title contains the term (**phrase**), 
with the search pattern and the matched titles.
- **summary.csv**: both counts and their slopes for all terms.


## Notes / Requirements
- For running the scripts in **Elsevier_Attacks** and **Elsevier_PTs**, you 
should obtain Elsevier key and place it in the file **config.json** within the 
script directory. **A_NoP.py** and **PT_NoP.py** both save their output as 
**PTs_NoP.csv**.
- For running the script **ACA.py**, you should obtain Twitter API bearer token 
and place it at the beginning of the script.
- For running the script **reddit.py**, you should obtain a Reddit client ID and 
secret and place them in the script.
- Python version for data preparation scripts: 3.8.6 (**Operational_Indicators**: 
3.10 or later).
- Python holidays package version: 0.13.
- Please check the requirements file with packages used for data preparation.

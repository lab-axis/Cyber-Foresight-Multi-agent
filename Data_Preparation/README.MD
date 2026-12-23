# Data Preparation Overview
This directory contains 7 Python scripts for building the features of our 
dataset. The features include monthly records for the following:

1. The number of cyber-attack incidents in each country for each attack type (NoI)<br>
2. The number of mentions of each attack type in Elsevier abstracts (A_NoM)<br>
3. The number of mentions of each Pertinent Technology (PT) in Elsevier abstracts (PT_NoM)<br>
4. The number of reddit posts about wars and political conflicts related to each country (ACA)<br>
5. The number of public holidays in each country (PH)<br>

## Hackmageddon Attacks
This directory contains the scripts **NoI_daily.py** and **NoI_monthly.py**, 
which extract the feature **NoI**. The script in the file **NoI_daily.py** 
reads **Hackmageddon** dataset in the file 
**Hackmageddon.csv**, and transforms textual Hackmageddon data to numerical 
format by counting the number of incidents (NoI) for each attack type and for 
each country. The output is the daily NoI between July 2011 and December 2025. 
The output is saved to the file **NoI_daily.csv**. The script in the file 
**NoI_monthly.py** reads the daily NoI in the file **NoI_daily.csv** and 
transforms it to the monthly NoI. The output is saved to the file 
**NoI_monthly.csv**.

## Elsevier Attacks
This directory contains the script **A_NoM.py**, which extracts the feature 
**A_NoM** using Elsevier API. The input to the script is the list of attack 
types hardcoded at the beginning of the script (please see the script for the 
detailed format). The output is the monthly mentions of each attack type in 
Elsevier research abstracts between July 2011 and June 2025. The output is 
saved to the file **Attacks_NoM.txt**, where each column in the file corresponds 
to a single attack type, according to the order provided, and each row 
corresponds to the month starting from July 2011.

## Elsevier PTs
This directory contains the script **PT_NoM.py**, which extracts the feature 
**PT_NoM** using Elsevier API. The input to the script is the list of PTs 
hardcoded at the beginning of the script (please see the script for the 
detailed format). The output is the monthly mentions of each PT in Elsevier 
research abstracts between July 2011 and June 2025. The output is saved to 
the file **PTs_NoM.txt**, where each column in the file corresponds to a single 
PT, according to the order provided, and each row corresponds to the month 
starting from July 2011.

## Google Trends
This directory contains the script **trends.py**, which looks for the number of 
google searches for keywords related to war per country and per month. The 
output dataset was not used any further as Google Trends API has strict rate 
limits and returns no data for North Korea.

## Twitter Tweets
This directory contains the script **ACA.py**, which extracts the feature 
**ACA** using Twitter API. The script in the file **ACA.py** counts for each 
country the number of tweets about wars and political conflicts related to 
that country. The output is the monthly count of these tweets for each country 
in the period between July 2011 and January 2025. The output is saved to the 
file **ACA.csv**. The output dataset is no longer useful for the updated 
version as Twitter API is not free anymore.

## Reddit Posts
This directory contains the script **reddit.py**, which outputs RedditData.csv 
using Reddit API. The script counts the number of posts about wars and political 
conflicts per country. The output is similar to Twitter but at a smaller scale. 
The resultant dataset is used to replace Twitter data.

## Python Holidays
This directory contains the script **PH.py**, which extracts the feature **PH** 
using the Python Holidays package. This script produces the csv file **PH.csv** 
with the monthly number of public holidays in 36 countries in the period 
between July 2011 until March 2025. Holidays package version: 0.34.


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


## Notes / Requirements
- For running **A_NoM.py** and **PT_NoM.py**, you should obtain Elsevier key and 
place it in the file **config.json** within the script directory.
- For running the script **ACA.py**, you should obtain Twitter API bearer token 
and place it at the beginning of the script.
- Python version for data preparation scripts: 3.8.6
- Python holidays package version: 0.34.
- Please check the requirements file with packages used for data preparation.

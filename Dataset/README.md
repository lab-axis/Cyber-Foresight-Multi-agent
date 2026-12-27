## Metadata

The file **CT-0711-0125.csv** contains 163 monthly rows (July 2011 to January 2025) with the column Date and 1,231 features. It is identical to **Data_Preparation/Cyber_Trend_Forecasting_All.csv**; the sources and the preparation of the features are described in [Data_Preparation/README.MD](../Data_Preparation/README.MD).

Below, we provide the name format of each feature within the dataset and explain its meaning:<br>

1- ATTACK-COUNTRY: The monthly number of incidents involving the attack type ATTACK in the country COUNTRY.<br>
2- ATTACK-?: The monthly number of incidents involving the attack type ATTACK, where the country is unknown.<br>
3- ATTACK-ALL: The monthly number of incidents involving the attack type ATTACK in all countries (sum).<br>
4- Papers_ATTACK: The monthly number of publications on the attack type ATTACK in Elsevier's Scopus database.<br>
5- War_Conflict_COUNTRY: The monthly number of Reddit posts about wars and political conflicts related to the country COUNTRY.<br>
6- War_Conflict_All: The monthly number of Reddit posts about wars and political conflicts related to all countries in the dataset (sum).<br>
7- COUNTRY_holiday: The monthly number of public holidays in the country COUNTRY.<br>
8- Holidays: The monthly number of public holidays in all countries in the dataset (sum).<br>
9- Solution_PT_Papers: The monthly number of publications on the pertinent technology PT in Elsevier's Scopus database.<br>


**Note:** Each country is referred to using its country code (e.g., GB refers to the United Kingdom).

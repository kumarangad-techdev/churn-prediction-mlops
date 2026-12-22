# Download the IBM Telco Customer Churn data

Download the public CSV from IBM's community sample dataset and place it at
`data/raw/telco_churn.csv`. Verify the current download page and dataset license before use.

Suggested source: Kaggle mirror "Telco Customer Churn" (the original IBM sample is also commonly
distributed from IBM Cognos Analytics assets). Because source pages and licenses can change,
record the URL, access date and license in this file before training.

Do not commit the downloaded file. The loader converts blank `TotalCharges` strings to missing
numeric values and maps `Churn` to 0/1.

# EDA findings

Run this file's conclusions only after downloading and profiling the IBM Telco data. Current
findings: the project must treat `Churn` as the target, blank `TotalCharges` as missing, and
`customerID` as an identifier excluded from modelling. The test set must remain untouched until
final evaluation. Any observed class ratio, missingness and segment gaps must be added after a
reproducible notebook run; they are intentionally not invented here.

import pdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# THIS SCRIPT IS INTENDED TO BE USED AS AN EXTENSION OF local_development.py WHICH IS PART OF THE EQUIPMENT-DIAGNOSTICS VALMET INSIGHT REPOSITORY

# Choose calculation based on analysis code
if 'PUMP_HYDRAULIC_POWER_CALCULATION_362753' in analysis_codes[0]:
    result = calculate_pump_hydraulic_power(data, model)
if 'ELECTRIC_MOTOR_TEMPERATURE_DIFFERENCE_CALCULATION' in analysis_codes[0]:
    result = calculate_motor_temp_diff(data, model)
if 'VALVE_FLOW_COEFFICIENT_CALCULATION' in analysis_codes[0]:
    result = calculate_flow_coefficient(data, model)
if 'FAN_HYDRAULIC_POWER_CALCULATION' in analysis_codes[0]:
    result = calculate_fan_hydraulic_power(data, model)
if 'EQUIPMENT_DIAGNOSTICS_KPI_STATIC_REFERENCE' in analysis_codes[0]:
    result = calculate_static_model(data, model)
if 'EQUIPMENT_DIAGNOSTICS_KPI_DYNAMIC_REFERENCE' in analysis_codes[0]:
    result = calculate_dynamic_model(data, model)


df = result.pivot_table(index='tag_timestamp', columns='signal_alias_code', values='tag_value').reset_index()
# Remove column name signal_alias_code from the index column caused by pivoting
df.columns.name = None
# Remove the _FILTERED from the end of x-axis columns
df.columns = [c.replace('_FILTERED', '') for c in df.columns]

# Select correct columns indifferent of equipment type
cols = ['POWER_ELECTRIC', 'CURRENT_IN', 'OPENING', 'POWER_HYDRO', 'TEMPERATURE_DEVIATION', 'FLOW_COEFFICIENT']
cols = [c for c in cols if c in df.columns]
df = df[cols].dropna().reset_index(drop=True)
#df = df.groupby(df.index // 60).median()
X = df.values

# Fit GMM 
# Find best BIC for optimal number of components
n_range = range(1, 8)
bics = [GaussianMixture(n_components=n, random_state=42).fit(X).bic(X) for n in n_range]
best_n = 1
for i in range(1, len(bics)):
    improvement = (bics[i-1] - bics[i]) / abs(bics[i-1])
    if improvement < 0.03: # pick fewest components where BIC improvement drops below %-threshold. Lower number = more clusters
        break
    best_n = n_range[i]

gmm = GaussianMixture(n_components=best_n, random_state=42, covariance_type='full').fit(X)
labels = gmm.predict(X)

# Plot BIC(Bayesian Information Criterion) scores
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(n_range, bics, color='steelblue')
axes[0].set_xlabel('Number of Components')
axes[0].set_ylabel('BIC')
axes[0].set_title('BIC Score per Component Count')
axes[0].axvline(best_n, color='red', linestyle='--', label=f'Best: {best_n}')
axes[0].legend()

# Plot clusters
colors = plt.cm.tab10(np.linspace(0, 1, best_n))
for i in range(best_n):
    mask = labels == i
    axes[1].scatter(X[mask, 0], X[mask, 1], s=8, alpha=0.5, color=colors[i], label=f'Cluster {i+1}')


axes[1].set_xlim(X[:, 0].min(), X[:, 0].max())
axes[1].set_ylim(0, X[:, 1].max())
axes[1].set_xlabel(cols[0])
axes[1].set_ylabel(cols[1])
axes[1].set_title(f'GMM Clustering (k={best_n})')
axes[1].legend(markerscale=3)

plt.tight_layout()
plt.savefig('gmm_analysis.png', dpi=150)
plt.show()

# Print summary
print(f"\nOptimal components: {best_n}")
for i in range(best_n):
    print(f"\nCluster {i+1}: weight={gmm.weights_[i]:.3f}")
    print(f"  Mean: {cols[1]}={gmm.means_[i,0]:.2f}, tag_value={gmm.means_[i,1]:.2f}")

'''
# Split data into clusters
cluster_dfs = {i: df.loc[labels == i] for i in range(best_n)}
'''
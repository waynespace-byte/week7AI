import pandas as pd
from aif360.datasets import CompasDataset, BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Load COMPAS dataset
dataset = CompasDataset()
print("Dataset loaded. Features:", len(dataset.feature_names))
print("Protected attribute: race (privileged: White=1, unprivileged: Black=0)")
print(f"Dataset size: {dataset.features.shape[0]}")

# Step 2: Compute bias metrics on original data
metric = BinaryLabelDatasetMetric(dataset, privileged_groups=[{'race': 1}], unprivileged_groups=[{'race': 0}])
print(f"Disparate Impact: {metric.disparate_impact():.2f} (ideal: 1.0)")
print(f"Statistical Parity Difference: {metric.statistical_parity_difference():.2f} (ideal: 0.0)")

# Step 3: Split data for training/testing 
X = dataset.features
y = dataset.labels.ravel()
protected = dataset.protected_attributes  
X_train, X_test, y_train, y_test, prot_train, prot_test = train_test_split(X, y, protected, test_size=0.3, random_state=42)

# Train a simple model (Random Forest)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Step 4: Create a proper test dataset for AIF360 
combined_data = np.hstack([X_test, y_test.reshape(-1, 1), prot_test[:, :1]])  
columns = dataset.feature_names + ['two_year_recid'] + ['race']  

test_dataset = BinaryLabelDataset(
    df=pd.DataFrame(combined_data, columns=columns),
    label_names=['two_year_recid'],
    protected_attribute_names=['race'],
    favorable_label=1,
    unfavorable_label=0
)
test_dataset.scores = y_pred.reshape(-1, 1)  # Add predictions

# Step 5: Compute classification metrics
classified_metric = ClassificationMetric(test_dataset, test_dataset, 
                                         privileged_groups=[{'race': 1}], 
                                         unprivileged_groups=[{'race': 0}])
print(f"Equal Opportunity Difference: {classified_metric.equal_opportunity_difference():.2f} (ideal: 0.0)")
print(f"Average Odds Difference: {classified_metric.average_odds_difference():.2f} (ideal: 0.0)")

# Step 6: Apply bias mitigation on original dataset
RW = Reweighing(privileged_groups=[{'race': 1}], unprivileged_groups=[{'race': 0}])
transformed_dataset = RW.fit_transform(dataset)

# Recompute metrics on transformed data
transformed_metric = BinaryLabelDatasetMetric(transformed_dataset, 
                                               privileged_groups=[{'race': 1}], 
                                               unprivileged_groups=[{'race': 0}])
print(f"After Mitigation - Disparate Impact: {transformed_metric.disparate_impact():.2f}")

# Step 7: Visualizations
labels = ['Original', 'Mitigated']
values = [metric.disparate_impact(), transformed_metric.disparate_impact()]
plt.bar(labels, values, color=['red', 'green'])
plt.ylabel('Disparate Impact Ratio')
plt.title('Bias Mitigation in COMPAS Dataset')
plt.axhline(y=1.0, color='blue', linestyle='--', label='Fair Threshold')
plt.legend()
plt.savefig('disparate_impact.png')
plt.show()

print("Audit complete. Visualizations saved as 'disparate_impact.png'.")

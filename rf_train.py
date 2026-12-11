import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt

# load data
data_dict = pickle.load(open(r'C:\Users\prart\PycharmProjects\HandGesturearticle\.venv\data.pickle', 'rb'))

raw_data = data_dict['data']
raw_labels = data_dict['labels']

# filter out inconsistent samples
valid_data = []
valid_labels = []

# Find expected length (most common length)
lengths = [len(d) for d in raw_data]
expected_len = max(set(lengths), key=lengths.count)

for d, l in zip(raw_data, raw_labels):
    if len(d) == expected_len:
        valid_data.append(d)
        valid_labels.append(l)

print(f" Filtered dataset: {len(valid_data)} valid samples (removed {len(raw_data) - len(valid_data)} corrupted ones)")

data = np.array(valid_data)
labels = np.array(valid_labels)

# Split into train and test sets
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# Train Random Forest
model = RandomForestClassifier()
model.fit(x_train, y_train)

# Predictions
y_predict = model.predict(x_test)

# Metrics
accuracy = accuracy_score(y_test, y_predict)
precision = precision_score(y_test, y_predict, average='weighted', zero_division=0)
recall = recall_score(y_test, y_predict, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_predict, average='weighted', zero_division=0)

print(f"\n Model Performance Metrics ")
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")

# Detailed per-class report
print("\nClassification Report:")
print(classification_report(y_test, y_predict, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_predict)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# Save model
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

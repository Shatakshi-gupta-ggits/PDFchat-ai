import pandas as pd
import numpy as np

# Sample Data
data = {
    "Maths": [85, 92, 78, 88],
    "Science": [90, 85, 80, 95],
    "English": [75, 88, 82, 91]
}
df = pd.DataFrame(data)
print("Original DataFrame:\n", df)

# Aggregates
print("\nSum of each column:\n", df.sum())
print("\nMean of each column:\n", df.mean())
print("\nMedian of each column:\n", df.median())
print("\nStandard Deviation:\n", df.std())
print("\nVariance:\n", df.var())
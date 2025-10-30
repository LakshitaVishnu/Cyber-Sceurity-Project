import pandas as pd

# Read original Tranco/Alexa CSV
df = pd.read_csv("data/alexa.csv", header=None)

# Keep only the second column (domains)
df = df[[1]]

# Rename column to "url"
df.to_csv("data/alexa.csv", index=False, header=["url"])

print("✅ Alexa CSV cleaned successfully!")

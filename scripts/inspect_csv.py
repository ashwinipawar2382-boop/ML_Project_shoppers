import pandas as pd
path = r"C:/Users/ASHWINI/OneDrive/Desktop/online_shoppers_intention__1_.csv"
df = pd.read_csv(path, nrows=0)
print(list(df.columns))

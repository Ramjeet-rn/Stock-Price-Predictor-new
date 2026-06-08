import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    "Day": [1, 2, 3, 4, 5],
    "Price": [100, 102, 104, 106, 108]
}

df = pd.DataFrame(data)

X = df[["Day"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[6]])

print("Predicted Stock Price:", prediction[0])

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df=pd.read_csv(r"Data analys/Machine learning/Advertising.csv")

x=df[["TV", "Radio", "Newspaper"]]
y=df["Sales"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print("Train ölçüsü:", x_train.shape)
print("Test ölçüsü:", x_test.shape)

model = LinearRegression()
model.fit(x_train, y_train)
texmin = model.predict(x_test)

print(f"Train dəqiqliyi (R²): {model.score(x_train, y_train):.4f}")
print(f"Test dəqiqliyi (R²):  {model.score(x_test, y_test):.4f}")

plt.figure(figsize=(8, 6))
plt.title("Advertising Prediction (Test Data)")
plt.xlabel("Real Sales")
plt.ylabel("Predicted Sales")
plt.scatter(y_test, texmin, label="Real vs Predicted", color="blue")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], label="Ideal Line", color="red")

plt.legend()
plt.grid(True)
plt.show()
# Variant A: TV=80, Radio=20, Qəzet=0
print("Variant A satışı:", model.predict([[80, 20, 0]])[0])

# Variant B: TV=20, Radio=0, Qəzet=80
print("Variant B satışı:", model.predict([[20, 0, 80]])[0])
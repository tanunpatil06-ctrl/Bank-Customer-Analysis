import pandas as pd
import webbrowser
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("bank-full.csv", sep=';')

total_rows = data.shape[0]
total_cols = data.shape[1]
avg_age = data['age'].mean()

deposit_yes = (data['y'] == 'yes').sum()
deposit_no = (data['y'] == 'no').sum()


data_ml = pd.get_dummies(data)

# Split data
X = data_ml.drop("y_yes", axis=1)
deposit = data_ml["y_yes"]   # renamed here

X_train, X_test, deposit_train, deposit_test = train_test_split(X, deposit, test_size=0.2)

# Model
model = DecisionTreeClassifier()
model.fit(X_train, deposit_train)

# Prediction
deposit_pred = model.predict(X_test)
accuracy = accuracy_score(deposit_test, deposit_pred)

# HTML content
html = f"""
<html>
<head>
<title>Bank Dataset Analysis</title>
</head>
<body>

<h1>Bank Dataset Analysis</h1>

<h2>1. Summary</h2>
<p><b>Total Rows:</b> {total_rows}</p>
<p><b>Total Columns:</b> {total_cols}</p>
<p><b>Average Age:</b> {avg_age:.2f}</p>
<p><b>Deposit Yes:</b> {deposit_yes}</p>
<p><b>Deposit No:</b> {deposit_no}</p>

<h2>2. Data Preview (First 20 Records)</h2>
<p>This table shows sample data from the dataset:</p>
{data.head(20).to_html(index=False)}

<h2>3. Column Names</h2>
<ul>
"""

for col in data.columns:
    html += f"<li>{col}</li>"

html += f"""
</ul>

<h2>4. Model Performance</h2>
<p><b>Model Used:</b> Decision Tree Classifier</p>
<p><b>Target Variable:</b> Deposit</p>
<p><b>Accuracy:</b> {accuracy:.2f}</p>

<h2>5. Description</h2>
{data.describe().to_html()}

</body>
</html>
"""
with open("output.html", "w") as f:
    f.write(html)

webbrowser.open("output.html")
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Sample dataset
# [Income, Loan Amount, Credit Score]
X = [
    [50000, 20000, 700],
    [60000, 25000, 650],
    [30000, 10000, 600],
    [80000, 30000, 750],
    [40000, 15000, 620]
]

# Labels: 1 = Approved, 0 = Not Approved
y = [1, 1, 0, 1, 0]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Prediction
new_applicant = [[55000, 22000, 680]]
prediction = model.predict(new_applicant)

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Not Approved")

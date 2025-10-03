import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# 1️⃣ Dataset Load
df = pd.read_excel("Bank_Marketing_Sample.xlsx")

# 2️⃣ Data Preprocessing
# Encode binary categorical variables
binary_cols = ['default','housing','loan','y']
le = LabelEncoder()
for col in binary_cols:
    df[col] = le.fit_transform(df[col])

# One-Hot Encoding for multi-class categorical variables
multi_cat_cols = ['job','marital','education','contact','month','day_of_week','poutcome']
df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

# 3️⃣ Feature Selection
X = df.drop('y', axis=1)
y = df['y']

# 4️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5️⃣ Model Building
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 6️⃣ Predictions
y_pred = clf.predict(X_test)

# 7️⃣ Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8️⃣ Visualization (Optional)
plt.figure(figsize=(20,10))
plot_tree(clf, filled=True, feature_names=X.columns, class_names=['No','Yes'], rounded=True)
plt.show()

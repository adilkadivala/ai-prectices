# excersize

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

titanic = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

# print(titanic)
titanic_clean = titanic.drop_duplicates()
titanic_clean = titanic_clean.drop(columns=['Cabin', 'Name', 'Ticket'])

# use cleaned data
df = titanic_clean.copy()

# encoding
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# dummy variables
embark_dummy = pd.get_dummies(df['Embarked'], prefix='Embarked')

# model
y = df['Survived']
X = df.drop(columns=['Survived', 'PassengerId', 'Embarked'])
X = pd.concat([X, embark_dummy], axis=1)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)

model = RandomForestClassifier(
    n_estimators=100,           # Number of trees in the forest (default=100)
    criterion='gini',           # Quality of split: 'gini' or 'entropy'
    max_depth=None,             # Maximum depth of each tree (None = until leaves are pure)
    min_samples_split=2,        # Min samples required to split an internal node
    min_samples_leaf=1,         # Min samples required to be at a leaf node
    max_features='sqrt',        # Number of features to consider for each split
    bootstrap=True,             # Whether to use bootstrap samples
    n_jobs=-1,                  # Number of jobs to run in parallel (-1 uses all processors)
    random_state=42             # Seed for reproducibility
)

history = model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

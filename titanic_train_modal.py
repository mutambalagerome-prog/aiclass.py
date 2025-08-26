import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

#load data (assume train.csv is download)
df = pd.read_csv('train.csv')

#basic processing:Handle missing values, encode categories
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna('S', inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)
df.drop(['Cabin', 'Ticket', 'Name','PassengerId'], axis=1, inplace=True)

#encode gender and embarked
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

#split into features and target
X = df.drop('Survived', axis=1)
y = df['Survived']

#train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print('data ready! x_train shape:', X_train.shape)
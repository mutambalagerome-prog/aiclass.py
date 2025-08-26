import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

#generate synthetic data
np.random.seed(42)
hours_studied = np.random.rand(100, 1)*10
passed_exam = (hours_studied + np.random.randn(100, 1)*2 > 5).astype(int)
print(f'{hours_studied} : {passed_exam}')

X=hours_studied
Y=passed_exam
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

#train model
model = LinearRegression()
model.fit(X_train, y_train)

#make predictions
y_pred = model.predict(X_test)
print(y_pred)

#evaluate the accuracy
accuracy = accuracy_score(y_test, (y_pred > 0.5).astype(int))
print(f"Accuracy: {accuracy * 100} %")

#visualise the results
plt.scatter(X_train,y_train,color='blue',label='Train data')
plt.scatter(X_test,y_test,color='red',label = 'Test data')


#plot the sigmoid curve
X_range = np.linspace(0,10,100).reshape(-1,1)
y_proba = model.predict(X_range
plt.plot(X_range, y_proba, color='green', label='Sigmoid Curve')
plt.xlabel('Hours Studied')
plt.ylabel('Probability of passing')
plt.title('Logistic Regression')
plt.legend()
plt.show()


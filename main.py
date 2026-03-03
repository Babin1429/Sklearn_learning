from sklearn.datasets import load_iris
from sklearn.model_selection  import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

iris = load_iris()
x= iris.data
y= iris.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.4)
model= LinearRegression()
model.fit(x_train,y_train)

y_predict= model.predict(x_test)
print(y_predict[:5])

MSE= mean_squared_error(y_test,y_predict)
print("MSE",MSE)
rsqr=r2_score(y_test,y_predict)
print("Rsquare value:",rsqr)
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("Dataset\Iris.csv")

df["sepalRatio"] = df["SepalLengthCm"] / df["SepalWidthCm"]
df["PetalRatio"] = df["PetalLengthCm"] / df["PetalWidthCm"]
df["sepalArea"] = df["SepalLengthCm"] * df["SepalWidthCm"]
df["PetalArea"] = df["PetalLengthCm"] * df["PetalWidthCm"]
df["LegthDifference"] = df["SepalLengthCm"] - df["PetalLengthCm"]
df["WidthDifference"] = df["SepalWidthCm"] - df["PetalWidthCm"]
df["Volume"] = (df["sepalArea"] * df["PetalArea"])

y = df["Species"]
x = df.drop(columns= ["Species", "Id"])

X_train, X_test, Y_train, Y_test = train_test_split(
    x,y, random_state=42, test_size=0.2
)

scaller = StandardScaler()
label = LabelEncoder()

X_train = scaller.fit_transform(X_train)
X_test = scaller.transform(X_test)

Y_train = label.fit_transform(Y_train)
Y_test = label.transform(Y_test)



X_train = pd.DataFrame(
    X_train,
    columns=scaller.get_feature_names_out(),
    )

X_test = pd.DataFrame(
    X_test,
    columns=scaller.get_feature_names_out(),
)




model = LogisticRegression(max_iter=100)

model.fit(X_train,Y_train)

model = joblib.dump(model, "iris_model.pkl")
scaller = joblib.dump(scaller, "scaller.pkl")
label = joblib.dump(label, "label_encoder.pkl")
import numpy as np  
import pandas as pd  
from sklearn.model_selection import train_test_split  
from sklearn.preprocessing import LabelEncoder  
from tensorflow.keras.models import Sequential  
from tensorflow.keras.layers import Dense, Dropout  
from tensorflow.keras.utils import to_categorical  
  
df = pd.read_csv("dataset/landmarks/bisindo_landmarks.csv")  
  
X = df.iloc[:, :-1].values  
y = df.iloc[:, -1].values  
  
mask = ~np.isnan(X).any(axis=1)  
X = X[mask]  
y = y[mask]  
  
mask = np.sum(X == 0, axis=1) < (0.8 * X.shape[1])  
X = X[mask]  
y = y[mask]  
  
X = X - np.mean(X, axis=0)  
X = X / (np.std(X, axis=0) + 1e-6)  
  
le = LabelEncoder()  
y_enc = le.fit_transform(y)  
y_cat = to_categorical(y_enc)  
  
X_train, X_test, y_train, y_test = train_test_split(  
    X, y_cat, test_size=0.2, random_state=42, stratify=y_enc  
)  
  
model = Sequential([  
    Dense(256, activation="relu", input_shape=(126,)),  
    Dropout(0.3),  
    Dense(128, activation="relu"),  
    Dropout(0.3),  
    Dense(y_cat.shape[1], activation="softmax")  
])  
  
model.compile(  
    optimizer="adam",  
    loss="categorical_crossentropy",  
    metrics=["accuracy"]  
)  
  
model.fit(  
    X_train,  
    y_train,  
    validation_data=(X_test, y_test),  
    epochs=50,  
    batch_size=32  
)  
  
loss, acc = model.evaluate(X_test, y_test)  
print("Test Accuracy:", acc)  
  
model.save("model/bisindo_model.h5")  
np.save("model/bisindo_labels.npy", le.classes_)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.data_loader import load_data
from src.model import build_model
from src.evaluate import evaluate

# Cargar el dataset procesado
df = load_data("data/customer_churn.csv")

# Codificar las columnas categóricas
encoder = LabelEncoder()

for column in df.select_dtypes(include="object").columns:
    df[column] = encoder.fit_transform(df[column])

# Separar características y variable objetivo
X = df.drop(["Churn", "customerID"], axis=1)
y = df["Churn"]

# Dividir los datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Crear y entrenar el modelo MLP
model = build_model()
model.fit(X_train, y_train)

print("Modelo MLP entrenado correctamente")
print("Datos de entrenamiento:", len(X_train))
print("Datos de prueba:", len(X_test))
# Evaluar el modelo
accuracy = evaluate(model, X_test, y_test)

print(f"Precisión del modelo: {accuracy:.4f}")
print(f"Precisión porcentual: {accuracy * 100:.2f}%")
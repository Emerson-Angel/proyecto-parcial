import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class DataLoader:
    def load_data(self, file_path):
        return pd.read_csv(file_path)

class DataPreprocessor:
    def __init__(self):
        self.scaler = None
        
    def preprocess(self, df):
        # Manejar missing y outliers (reemplazar 99 con NaN, imputar mediana)
        df = df.copy()
        for col in df.columns:
            if col != 'p403PSNiñAnemia':
                df[col] = df[col].replace(99, np.nan)
                if df[col].isnull().any():
                    df[col].fillna(df[col].median(), inplace=True)
        
        # Separar features y target
        X = df.drop('p403PSNiñAnemia', axis=1)
        y = df['p403PSNiñAnemia']
        
        # Escalar features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y

class FeatureEngineer(DataPreprocessor):
    def engineer_features(self, df):
        df = df.copy()
        # Crear feature 'ConsumoSaludable' como suma de frecuencias saludables
        healthy_cols = ['p909FrecVerduras', 'FrecFrutas', 'p909FrecCarnR', 'p909FrecCarnAves', 
                        'p909FrecHuev', 'p909FrecPesc', 'p909FrecLeche', 'p909FrecMenestr']
        df['ConsumoSaludable'] = df[healthy_cols].sum(axis=1)
        return df

class ModelTrainer:
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000)

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        param_grid = {'C': [0.1, 1, 10]}
        grid = GridSearchCV(self.model, param_grid, cv=3, scoring='roc_auc')
        grid.fit(X_train, y_train)
        self.model = grid.best_estimator_
        return X_test, y_test, grid.best_params_

class ModelEvaluator:
    def evaluate(self, model, X_test, y_test):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='binary', zero_division=0),
            'Recall': recall_score(y_test, y_pred, average='binary', zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, average='binary', zero_division=0),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        }
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        # Visualización
        plt.figure(figsize=(6,4))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
        plt.title('Matriz de Confusión')
        plt.ylabel('Real')
        plt.xlabel('Predicción')
        plt.savefig('confusion_matrix.png')
        plt.close()
        
        return metrics, conf_matrix

class Predictor:
    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict(self, new_data):
        new_data_scaled = self.scaler.transform(new_data)
        pred = self.model.predict(new_data_scaled)
        prob = self.model.predict_proba(new_data_scaled)[:, 1]
        return pred, prob
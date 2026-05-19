import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def train():
    if not os.path.exists('data/salary_dataset.csv'):
        print("Dataset not found! Please run data_generator.py first.")
        return

    df = pd.DataFrame(pd.read_csv('data/salary_dataset.csv'))

    # Encode categorical variables
    encoders = {}
    for col in ['Education_Level', 'Job_Role']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    # Target encoding
    le_target = LabelEncoder()
    df['Salary_Category'] = le_target.fit_transform(df['Salary_Category'])
    encoders['Salary_Category'] = le_target

    X = df.drop('Salary_Category', axis=1)
    y = df['Salary_Category']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/model.pkl')
    joblib.dump(encoders, 'models/encoders.pkl')
    print("Model and encoders saved to models/")

if __name__ == '__main__':
    train()

import pandas as pd
import numpy as np
import random
import os

def generate_health_data(num_samples=1000):
    np.random.seed(42)
    random.seed(42)

    age = np.random.randint(20, 80, num_samples)
    bmi = np.random.uniform(18.5, 40.0, num_samples)
    
    # Blood pressure typically has systolic and diastolic, but we can simplify or use typical formats like 120/80. 
    # For a machine learning model, representing it as a single number (e.g., systolic) or two numerical columns is better.
    # The prompt says "Blood Pressure", so let's use Systolic BP for simplicity.
    blood_pressure = np.random.randint(90, 180, num_samples) 
    
    glucose_level = np.random.uniform(70.0, 200.0, num_samples)
    smoking_status = np.random.choice(['Never', 'Former', 'Current'], num_samples, p=[0.5, 0.3, 0.2])

    risks = []
    for a, b, bp, gluc, smoke in zip(age, bmi, blood_pressure, glucose_level, smoking_status):
        risk_score = 0
        
        if a > 50: risk_score += 2
        if b > 30: risk_score += 2
        elif b > 25: risk_score += 1
        
        if bp > 140: risk_score += 3
        elif bp > 120: risk_score += 1
        
        if gluc > 140: risk_score += 3
        elif gluc > 100: risk_score += 1
        
        if smoke == 'Current': risk_score += 3
        elif smoke == 'Former': risk_score += 1
        
        if risk_score >= 8:
            risks.append('High')
        elif risk_score >= 4:
            risks.append('Medium')
        else:
            risks.append('Low')

    df = pd.DataFrame({
        'Age': age,
        'BMI': np.round(bmi, 1),
        'Blood_Pressure': blood_pressure,
        'Glucose_Level': np.round(glucose_level, 1),
        'Smoking_Status': smoking_status,
        'Health_Risk_Level': risks
    })

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/health_dataset.csv', index=False)
    print("Dataset generated at data/health_dataset.csv")

if __name__ == '__main__':
    generate_health_data()

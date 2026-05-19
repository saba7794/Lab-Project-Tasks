import pandas as pd
import numpy as np
import random
import os

def generate_salary_data(num_samples=1000):
    np.random.seed(42)
    random.seed(42)

    years_experience = np.random.randint(0, 40, num_samples)
    education_levels = ['High School', 'Bachelor', 'Master', 'PhD']
    education = np.random.choice(education_levels, num_samples, p=[0.2, 0.4, 0.3, 0.1])
    job_roles = ['Developer', 'Data Scientist', 'Manager', 'Analyst', 'HR', 'Sales']
    job_role = np.random.choice(job_roles, num_samples)
    working_hours = np.random.randint(20, 60, num_samples)

    # Simple logic to determine salary category
    salaries = []
    for exp, edu, role, hours in zip(years_experience, education, job_role, working_hours):
        base = 30000
        base += exp * 2000
        if edu == 'Bachelor': base += 10000
        elif edu == 'Master': base += 25000
        elif edu == 'PhD': base += 45000
        
        if role in ['Data Scientist', 'Manager']: base += 20000
        elif role == 'Developer': base += 15000
        
        base += (hours - 40) * 500

        # Adding some noise
        base += np.random.normal(0, 5000)

        # Categorize
        if base < 50000:
            category = 'Low'
        elif base < 90000:
            category = 'Medium'
        else:
            category = 'High'
        
        salaries.append(category)

    df = pd.DataFrame({
        'Years_of_Experience': years_experience,
        'Education_Level': education,
        'Job_Role': job_role,
        'Working_Hours_per_Week': working_hours,
        'Salary_Category': salaries
    })

    # Save to csv
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/salary_dataset.csv', index=False)
    print("Dataset generated at data/salary_dataset.csv")

if __name__ == '__main__':
    generate_salary_data()

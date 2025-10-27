"""
Generate sample churn prediction dataset for telecom/banking sector
"""
import pandas as pd
import numpy as np

def generate_customer_churn_data(n_samples=10000):
    """
    Generate synthetic customer churn dataset
    """
    np.random.seed(42)
    
    # Customer Demographics
    customer_id = range(1, n_samples + 1)
    age = np.random.randint(18, 80, n_samples)
    gender = np.random.choice(['Male', 'Female'], n_samples)
    
    # Location
    cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia']
    city = np.random.choice(cities, n_samples)
    
    # Subscription/Membership
    tenure_months = np.random.randint(1, 73, n_samples)
    contract_type = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, 
                                     p=[0.5, 0.35, 0.15])
    
    # Service usage
    monthly_charges = np.random.uniform(20, 120, n_samples)
    total_charges = tenure_months * monthly_charges + np.random.normal(0, 100, n_samples)
    total_charges = np.maximum(total_charges, 0)
    
    # Payment info
    payment_method = np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], 
                                      n_samples, p=[0.35, 0.2, 0.2, 0.25])
    paperless_billing = np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4])
    
    # Service features
    phone_service = np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1])
    multiple_lines = np.random.choice(['Yes', 'No', 'No phone service'], n_samples, 
                                     p=[0.5, 0.4, 0.1])
    
    internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, 
                                       p=[0.35, 0.45, 0.2])
    online_security = np.random.choice(['Yes', 'No', 'No internet service'], n_samples,
                                      p=[0.3, 0.5, 0.2])
    online_backup = np.random.choice(['Yes', 'No', 'No internet service'], n_samples,
                                    p=[0.35, 0.45, 0.2])
    device_protection = np.random.choice(['Yes', 'No', 'No internet service'], n_samples,
                                        p=[0.35, 0.45, 0.2])
    tech_support = np.random.choice(['Yes', 'No', 'No internet service'], n_samples,
                                   p=[0.3, 0.5, 0.2])
    streaming_tv = np.random.choice(['Yes', 'No', 'No internet service'], n_samples,
                                    p=[0.4, 0.4, 0.2])
    streaming_movies = np.random.choice(['Yes', 'No', 'No internet service'], n_samples,
                                       p=[0.4, 0.4, 0.2])
    
    # Additional features
    num_products = np.random.randint(1, 8, n_samples)
    customer_support_calls = np.random.poisson(2, n_samples)
    
    # Create correlated churn probability
    churn_score = (
        (tenure_months < 12) * 3 +
        (monthly_charges > 90) * 2 +
        (payment_method == 'Electronic check') * 2 +
        (contract_type == 'Month-to-month') * 3 +
        (customer_support_calls > 3) * 2 +
        np.random.normal(0, 1, n_samples) * 2
    )
    
    churn = (churn_score > 3).astype(int)
    
    data = pd.DataFrame({
        'customerID': customer_id,
        'gender': gender,
        'SeniorCitizen': (age > 65).astype(int),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.5, 0.5]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': tenure_months,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract_type,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'City': city,
        'NumProducts': num_products,
        'SupportCalls': customer_support_calls,
        'Churn': churn
    })
    
    return data

if __name__ == "__main__":
    print("Generating customer churn dataset...")
    df = generate_customer_churn_data(10000)
    df.to_csv('customer_churn_data.csv', index=False)
    print(f"Dataset created with {len(df)} records")
    print(f"Churn rate: {df['Churn'].mean()*100:.2f}%")
    print("\nFirst few rows:")
    print(df.head())

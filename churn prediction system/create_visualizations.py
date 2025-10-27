"""
Create visualizations and insights for churn prediction
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

def create_churn_insights():
    """
    Generate comprehensive visualizations and insights
    """
    print("Creating churn prediction insights...")
    
    # Load data
    df = pd.read_csv('customer_churn_data.csv')
    
    # Create output directory for images
    os.makedirs('static', exist_ok=True)
    os.makedirs('static/img', exist_ok=True)
    
    # 1. Churn Distribution
    plt.figure(figsize=(10, 6))
    churn_counts = df['Churn'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    plt.pie(churn_counts.values, labels=['Retained', 'Churned'], autopct='%1.1f%%',
            colors=colors, startangle=90, textprops={'fontsize': 14, 'weight': 'bold'})
    plt.title('Customer Churn Distribution', fontsize=16, fontweight='bold', pad=20)
    plt.savefig('static/img/churn_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[OK] Created churn distribution chart")
    
    # 2. Churn by Tenure
    df['TenureCategory'] = pd.cut(df['tenure'], bins=[0, 12, 24, 36, float('inf')],
                                  labels=['0-12', '13-24', '25-36', '36+'])
    churn_by_tenure = df.groupby('TenureCategory')['Churn'].mean()
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(churn_by_tenure.index, churn_by_tenure.values * 100, 
                   color=['#e74c3c', '#f39c12', '#f1c40f', '#27ae60'])
    plt.xlabel('Tenure (Months)', fontsize=12, fontweight='bold')
    plt.ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Churn Rate by Customer Tenure', fontsize=16, fontweight='bold', pad=20)
    plt.ylim(0, 100)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.savefig('static/img/churn_by_tenure.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[OK] Created tenure analysis")
    
    # 3. Churn by Contract Type
    churn_by_contract = df.groupby('Contract')['Churn'].mean().sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(churn_by_contract.index, churn_by_contract.values * 100,
                   color=['#e74c3c', '#f39c12', '#27ae60'])
    plt.xlabel('Contract Type', fontsize=12, fontweight='bold')
    plt.ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Churn Rate by Contract Type', fontsize=16, fontweight='bold', pad=20)
    plt.ylim(0, 100)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.savefig('static/img/churn_by_contract.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[OK] Created contract analysis")
    
    # 4. Churn by Monthly Charges
    df['ChargeCategory'] = pd.cut(df['MonthlyCharges'], bins=[0, 50, 80, 100, 200],
                                  labels=['Low (0-50)', 'Medium (50-80)', 'High (80-100)', 'Very High (100+)'])
    churn_by_charges = df.groupby('ChargeCategory')['Churn'].mean()
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(churn_by_charges.index, churn_by_charges.values * 100,
                   color=['#27ae60', '#f39c12', '#e67e22', '#e74c3c'])
    plt.xlabel('Monthly Charges ($)', fontsize=12, fontweight='bold')
    plt.ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Churn Rate by Monthly Charges', fontsize=16, fontweight='bold', pad=20)
    plt.ylim(0, 100)
    plt.xticks(rotation=15)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.savefig('static/img/churn_by_charges.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[OK] Created charges analysis")
    
    # 5. Feature Importance (if model exists)
    if os.path.exists('churn_model.pkl'):
        loaded = joblib.load('churn_model.pkl')
        # Try to get feature importance
        model = loaded['model']
        try:
            importance = model.feature_importances_
        except:
            importance = np.abs(model.coef_[0])
        
        feature_names = loaded['features']
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(15)
        
        plt.figure(figsize=(12, 8))
        plt.barh(feature_importance_df['feature'], feature_importance_df['importance'],
                color='#3498db')
        plt.xlabel('Importance', fontsize=12, fontweight='bold')
        plt.ylabel('Features', fontsize=12, fontweight='bold')
        plt.title('Top 15 Feature Importance for Churn Prediction', fontsize=16, fontweight='bold', pad=20)
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.savefig('static/img/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("[OK] Created feature importance chart")
    
    # 6. Churn by Payment Method
    churn_by_payment = df.groupby('PaymentMethod')['Churn'].mean().sort_values(ascending=False)
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(churn_by_payment)), churn_by_payment.values * 100,
                   color=['#e74c3c', '#e67e22', '#f39c12', '#f1c40f'])
    plt.xticks(range(len(churn_by_payment)), churn_by_payment.index, rotation=15)
    plt.xlabel('Payment Method', fontsize=12, fontweight='bold')
    plt.ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Churn Rate by Payment Method', fontsize=16, fontweight='bold', pad=20)
    plt.ylim(0, 100)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.savefig('static/img/churn_by_payment.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[OK] Created payment method analysis")
    
    # 7. Demographics Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Gender
    churn_by_gender = df.groupby('gender')['Churn'].mean()
    bars1 = axes[0].bar(churn_by_gender.index, churn_by_gender.values * 100, 
                       color=['#9b59b6', '#e74c3c'])
    axes[0].set_title('Churn by Gender', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
    axes[0].set_ylim(0, 100)
    
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Senior Citizen
    churn_by_senior = df.groupby('SeniorCitizen')['Churn'].mean()
    labels = ['Non-Senior', 'Senior']
    bars2 = axes[1].bar(labels, churn_by_senior.values * 100, 
                       color=['#2ecc71', '#e74c3c'])
    axes[1].set_title('Churn by Age Category', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
    axes[1].set_ylim(0, 100)
    
    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('static/img/demographics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[OK] Created demographics analysis")
    
    print("\n[OK] All visualizations created successfully!")
    print("Images saved in static/img/ directory")


if __name__ == "__main__":
    create_churn_insights()

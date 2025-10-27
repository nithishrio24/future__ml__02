"""
Main script to run the complete churn prediction pipeline
"""
import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print('='*60)
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print(result.stderr)
        print(f"✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}")
        print(e.stderr)
        return False

def main():
    """Run the complete pipeline"""
    print("="*60)
    print("CUSTOMER CHURN PREDICTION SYSTEM - COMPLETE PIPELINE")
    print("="*60)
    
    steps = [
        ("python generate_data.py", "Generate Dataset"),
        ("python churn_predictor.py", "Train ML Models"),
        ("python create_visualizations.py", "Create Visualizations")
    ]
    
    success_count = 0
    for command, description in steps:
        if run_command(command, description):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE!")
    print(f"Successfully completed {success_count}/{len(steps)} steps")
    print("="*60)
    
    if success_count == len(steps):
        print("\n✓ All steps completed successfully!")
        print("✓ Open index.html to view the dashboard")
        print("\nFiles created:")
        print("  - customer_churn_data.csv (Dataset)")
        print("  - churn_model.pkl (Trained model)")
        print("  - static/img/*.png (Visualizations)")
        print("  - index.html (Dashboard)")
    else:
        print("\n⚠ Some steps failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()

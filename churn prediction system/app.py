"""
Flask application to serve the churn prediction dashboard and provide API
"""
from flask import Flask, render_template_string, jsonify
import os
from churn_predictor import ChurnPredictor

app = Flask(__name__)
predictor = ChurnPredictor()

# Load the trained model if it exists
if os.path.exists('churn_model.pkl'):
    predictor.load_model('churn_model.pkl')
    model_loaded = True
else:
    model_loaded = False

# Read the HTML file
with open('index.html', 'r', encoding='utf-8') as f:
    dashboard_html = f.read()

@app.route('/')
def dashboard():
    """Serve the main dashboard"""
    return render_template_string(dashboard_html)

@app.route('/api/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'best_model': predictor.best_model_name if model_loaded else None
    })

@app.route('/api/model_info')
def model_info():
    """Get model information"""
    if not model_loaded:
        return jsonify({'error': 'Model not loaded'}), 404
    
    return jsonify({
        'model_name': predictor.best_model_name,
        'features': predictor.features,
        'feature_count': len(predictor.features) if predictor.features else 0
    })

if __name__ == '__main__':
    print("="*60)
    print("Customer Churn Prediction System - Flask Server")
    print("="*60)
    print("\nStarting server...")
    print("Dashboard available at: http://localhost:5000")
    print("\nAPI Endpoints:")
    print("  - /api/health - Health check")
    print("  - /api/model_info - Model information")
    print("\nPress Ctrl+C to stop the server")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)

"""
API Endpoints for Continuous Learning
Allows the model to learn from new data and linear model predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from continuous_learning import ContinuousLearner
import os

app = Flask(__name__)
CORS(app)

learner = ContinuousLearner()

@app.route('/health', methods=['GET'])
def health():
    """Health check"""
    metadata = learner.load_metadata()
    return jsonify({
        'status': 'healthy',
        'model_loaded': os.path.exists('models/fpl_neural_model.h5'),
        'learning_enabled': True,
        'total_samples_learned': metadata.get('total_samples', 0),
        'last_retrain': metadata.get('last_retrain')
    })

@app.route('/learn/from-linear', methods=['POST'])
def learn_from_linear():
    """
    Learn from linear model predictions
    Request: { players: [...], linear_scores: [...] }
    """
    try:
        data = request.get_json()
        players = data.get('players', [])
        linear_scores = data.get('linear_scores', [])
        
        if len(players) != len(linear_scores):
            return jsonify({
                'success': False,
                'error': 'Players and scores must have same length'
            }), 400
        
        # Learn from linear predictions
        samples_added = learner.learn_from_linear_models(players, linear_scores)
        
        return jsonify({
            'success': True,
            'samples_added': samples_added,
            'message': f'Added {samples_added} samples from linear models'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/learn/from-actual', methods=['POST'])
def learn_from_actual():
    """
    Learn from actual FPL points (after gameweek ends)
    Request: { player_id: 123, features: [...], actual_points: 8 }
    """
    try:
        data = request.get_json()
        features = data.get('features', [])
        actual_points = data.get('actual_points', 0)
        
        if not features or actual_points == 0:
            return jsonify({
                'success': False,
                'error': 'Features and actual_points required'
            }), 400
        
        # Online learning update
        success = learner.online_learning_update(features, actual_points)
        
        return jsonify({
            'success': success,
            'message': 'Model updated with actual points' if success else 'Update failed'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/learn/retrain', methods=['POST'])
def retrain_model():
    """
    Trigger incremental retraining if enough new data collected
    """
    try:
        min_samples = request.json.get('min_samples', 100)
        
        success = learner.incremental_retrain(min_new_samples=min_samples)
        
        metadata = learner.load_metadata()
        
        return jsonify({
            'success': success,
            'message': 'Model retrained' if success else 'Not enough new data',
            'total_samples': metadata.get('total_samples', 0),
            'last_retrain': metadata.get('last_retrain')
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/learn/collect-data', methods=['POST'])
def collect_new_data():
    """
    Collect new data from FPL API (run weekly after gameweek)
    """
    try:
        samples_collected = learner.collect_new_data_from_fpl_api()
        
        return jsonify({
            'success': True,
            'samples_collected': samples_collected,
            'message': f'Collected {samples_collected} new samples from FPL API'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/learn/status', methods=['GET'])
def learning_status():
    """Get learning status and metadata"""
    metadata = learner.load_metadata()
    
    # Check new data cache
    new_data_count = 0
    if os.path.exists(learner.new_data_file):
        import pandas as pd
        df = pd.read_csv(learner.new_data_file)
        new_data_count = len(df)
    
    return jsonify({
        'success': True,
        'metadata': metadata,
        'new_data_samples': new_data_count,
        'ready_for_retrain': new_data_count >= 100
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)


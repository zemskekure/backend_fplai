"""
Flask API for FPL Neural Network Model
Provides endpoints for player scoring predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from neural_model import FPLNeuralScorer
from continuous_learning import ContinuousLearner
import os

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from your frontend

# Initialize model
scorer = FPLNeuralScorer()
model_loaded = False

# Initialize continuous learner
learner = ContinuousLearner()

def ensure_model_loaded():
    """Ensure model is loaded (create default if not exists)"""
    global model_loaded, scorer
    if not model_loaded:
        try:
            scorer.load_model()
            model_loaded = True
        except FileNotFoundError:
            # Build default model (untrained, will use default predictions)
            scorer.build_model()
            model_loaded = True
            print("⚠️ No trained model found. Using default untrained model.")

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': model_loaded})

@app.route('/predict', methods=['POST'])
def predict_player():
    """
    Predict player points using neural network.
    
    Request body:
    {
        "player": {
            "id": 1,
            "expectedPoints": 5.2,
            "form": 6.5,
            ...
        },
        "fixtures": [...],
        "teams": [...]
    }
    """
    ensure_model_loaded()
    
    try:
        data = request.get_json()
        player = data.get('player', {})
        fixtures = data.get('fixtures', [])
        teams = data.get('teams', [])
        
        # Prepare features
        features = scorer.prepare_features(player, fixtures, teams)
        
        # Predict
        predicted_points = scorer.predict(features, normalize=False)
        
        return jsonify({
            'success': True,
            'predicted_points': float(predicted_points),
            'player_id': player.get('id'),
            'player_name': player.get('name', 'Unknown')
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict points for multiple players at once.
    
    Request body:
    {
        "players": [...],
        "fixtures": [...],
        "teams": [...]
    }
    """
    ensure_model_loaded()
    
    try:
        data = request.get_json()
        players = data.get('players', [])
        fixtures = data.get('fixtures', [])
        teams = data.get('teams', [])
        
        # Prepare features for all players
        features_list = []
        player_ids = []
        
        for player in players:
            features = scorer.prepare_features(player, fixtures, teams)
            features_list.append(features)
            player_ids.append(player.get('id'))
        
        # Predict batch
        predictions = scorer.predict_batch(features_list, normalize=False)
        
        # Format results
        results = [
            {
                'player_id': pid,
                'predicted_points': float(pred)
            }
            for pid, pred in zip(player_ids, predictions)
        ]
        
        return jsonify({
            'success': True,
            'predictions': results
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/score', methods=['POST'])
def score_player():
    """
    Score player using neural network (similar to predict but returns normalized score 0-100).
    This replaces the linear calculatePlayerScoreBasic/calculatePlayerScoreRodeo functions.
    
    Request body same as /predict
    """
    ensure_model_loaded()
    
    try:
        data = request.get_json()
        player = data.get('player', {})
        fixtures = data.get('fixtures', [])
        teams = data.get('teams', [])
        
        # Prepare features
        features = scorer.prepare_features(player, fixtures, teams)
        
        # Predict points
        predicted_points = scorer.predict(features, normalize=False)
        
        # Normalize to 0-100 score (assuming max realistic points per GW is ~20)
        # This is similar to your existing score calculation
        normalized_score = min(100, max(0, (predicted_points / 20) * 100))
        
        return jsonify({
            'success': True,
            'score': float(normalized_score),
            'predicted_points': float(predicted_points),
            'player_id': player.get('id'),
            'player_name': player.get('name', 'Unknown')
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/learn/from-linear', methods=['POST'])
def learn_from_linear():
    """
    Learn from linear model predictions (Basic/Rodeo models)
    This allows the neural network to learn from your existing linear models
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
        
        metadata = learner.load_metadata()
        
        return jsonify({
            'success': True,
            'samples_added': samples_added,
            'total_samples_learned': metadata.get('total_samples', 0),
            'message': f'Added {samples_added} samples from linear models. Model will improve over time!'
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
        min_samples = request.json.get('min_samples', 100) if request.json else 100
        
        success = learner.incremental_retrain(min_new_samples=min_samples)
        
        metadata = learner.load_metadata()
        
        return jsonify({
            'success': success,
            'message': 'Model retrained successfully!' if success else 'Not enough new data yet (need 100+ samples)',
            'total_samples': metadata.get('total_samples', 0),
            'last_retrain': metadata.get('last_retrain')
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/learn/status', methods=['GET'])
def learning_status():
    """Get learning status"""
    metadata = learner.load_metadata()
    
    # Check new data cache
    new_data_count = 0
    if os.path.exists(learner.new_data_file):
        import pandas as pd
        try:
            df = pd.read_csv(learner.new_data_file)
            new_data_count = len(df)
        except:
            pass
    
    return jsonify({
        'success': True,
        'total_samples_learned': metadata.get('total_samples', 0),
        'new_data_samples': new_data_count,
        'ready_for_retrain': new_data_count >= 100,
        'last_retrain': metadata.get('last_retrain'),
        'update_count': metadata.get('update_count', 0)
    })

@app.route('/compare', methods=['POST'])
def compare_players():
    """
    Compare two players and return improvement score.
    Useful for transfer recommendations.
    
    Request body:
    {
        "player_out": {...},
        "player_in": {...},
        "fixtures": [...],
        "teams": [...]
    }
    """
    ensure_model_loaded()
    
    try:
        data = request.get_json()
        player_out = data.get('player_out', {})
        player_in = data.get('player_in', {})
        fixtures = data.get('fixtures', [])
        teams = data.get('teams', [])
        
        # Score both players
        features_out = scorer.prepare_features(player_out, fixtures, teams)
        features_in = scorer.prepare_features(player_in, fixtures, teams)
        
        score_out = scorer.predict(features_out, normalize=False)
        score_in = scorer.predict(features_in, normalize=False)
        
        improvement = score_in - score_out
        
        return jsonify({
            'success': True,
            'player_out': {
                'id': player_out.get('id'),
                'name': player_out.get('name'),
                'score': float(score_out)
            },
            'player_in': {
                'id': player_in.get('id'),
                'name': player_in.get('name'),
                'score': float(score_in)
            },
            'improvement': float(improvement),
            'recommendation': 'transfer' if improvement > 2.0 else 'hold'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Get port from environment (Railway, Render, etc. set this)
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') != 'production'
    
    print("🚀 Starting FPL Neural Network API...")
    print(f"📡 API will be available on port {port}")
    print("📝 Endpoints:")
    print("   POST /predict - Predict single player points")
    print("   POST /predict/batch - Predict multiple players")
    print("   POST /score - Score player (0-100)")
    print("   POST /compare - Compare two players")
    print("   GET /health - Health check")
    
    app.run(debug=debug, host='0.0.0.0', port=port)


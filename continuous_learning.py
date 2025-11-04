"""
Continuous Learning System for FPL Neural Network
Updates the model with new data over time
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import json
from neural_model import FPLNeuralScorer
import tensorflow as tf

class ContinuousLearner:
    """
    System to continuously update the neural network model with new data
    """
    
    def __init__(self):
        self.data_file = 'data/historical_fpl_data.csv'
        self.new_data_file = 'data/new_data_cache.csv'
        self.metadata_file = 'data/learning_metadata.json'
        self.model_path = 'models/fpl_neural_model.h5'
        self.scorer = FPLNeuralScorer()
        
    def load_metadata(self):
        """Load learning metadata (last update, data count, etc.)"""
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {
            'last_update': None,
            'total_samples': 0,
            'update_count': 0,
            'last_retrain': None
        }
    
    def save_metadata(self, metadata):
        """Save learning metadata"""
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def collect_new_data_from_fpl_api(self):
        """
        Collect new gameweek data from FPL API
        This should be run weekly after each gameweek
        """
        import requests
        
        print("📊 Collecting new FPL data...")
        
        # Get current bootstrap data
        response = requests.get('https://fantasy.premierleague.com/api/bootstrap-static/')
        data = response.json()
        
        # Get current gameweek
        current_gw = next(e['id'] for e in data['events'] if e['is_current'])
        
        # Get player data
        players = data['elements']
        teams = data['teams']
        
        new_samples = []
        
        for player in players:
            # Get player's gameweek history
            player_id = player['id']
            player_history = requests.get(
                f'https://fantasy.premierleague.com/api/element-summary/{player_id}/'
            ).json()
            
            # Process each gameweek
            for gw in player_history.get('history', []):
                if gw['round'] == current_gw - 1:  # Last completed gameweek
                    # Extract features (same as training data format)
                    sample = self.extract_features_from_gw(player, gw, teams, data)
                    new_samples.append(sample)
        
        if new_samples:
            df_new = pd.DataFrame(new_samples)
            
            # Append to cache
            if os.path.exists(self.new_data_file):
                df_existing = pd.read_csv(self.new_data_file)
                df_new = pd.concat([df_existing, df_new], ignore_index=True)
            
            df_new.to_csv(self.new_data_file, index=False)
            print(f"✅ Collected {len(new_samples)} new samples")
            return len(new_samples)
        
        return 0
    
    def extract_features_from_gw(self, player, gw_data, teams, bootstrap_data):
        """Extract features from a gameweek's data"""
        # This mirrors the feature engineering from prepare_training_data.py
        return {
            'ep_next': player.get('ep_next', 0),
            'ep_this': player.get('ep_this', 0),
            'form': player.get('form', 0),
            'points_per_game': player.get('points_per_game', 0),
            'total_points': player.get('total_points', 0),
            'price': player.get('now_cost', 0) / 10,
            'selected_by': player.get('selected_by_percent', 0),
            'ict_index': player.get('ict_index', 0),
            'influence': player.get('influence', 0),
            'creativity': player.get('creativity', 0),
            'threat': player.get('threat', 0),
            'bonus': gw_data.get('bonus', 0),
            'minutes': gw_data.get('minutes', 0),
            'fixture_difficulty_gw1': 3.0,  # Would need to calculate from fixtures
            'fixture_difficulty_gw2': 3.0,
            'fixture_difficulty_gw3': 3.0,
            'fixture_difficulty_gw4': 3.0,
            'fixture_difficulty_gw5': 3.0,
            'xG': gw_data.get('expected_goals', 0),
            'xA': gw_data.get('expected_assists', 0),
            'xG90': (gw_data.get('expected_goals', 0) * 90) / max(gw_data.get('minutes', 1), 1),
            'xA90': (gw_data.get('expected_assists', 0) * 90) / max(gw_data.get('minutes', 1), 1),
            'value_per_million': (player.get('points_per_game', 0) / (player.get('now_cost', 1) / 10)),
            'ownership_trend': 0.0,  # Would need historical tracking
            'team_strength': 3.0,
            'opponent_strength_gw1': 3.0,
            'position_id': player.get('element_type', 3),
            'actual_points': gw_data.get('total_points', 0)  # Points scored this gameweek
        }
    
    def learn_from_linear_models(self, current_team_data, linear_predictions):
        """
        Learn from linear model predictions (Basic/Rodeo models)
        This creates a hybrid approach where the neural network learns from
        both actual FPL points AND linear model predictions
        """
        print("🧠 Learning from linear model predictions...")
        
        # Convert linear predictions to training format
        training_samples = []
        
        for player_data, linear_score in zip(current_team_data, linear_predictions):
            # Convert linear score to expected points (reverse of normalization)
            expected_points = (linear_score / 100) * 20  # Assuming max 20 points per GW
            
            # Extract features from player data
            features = self.extract_features_from_player(player_data)
            features['actual_points'] = expected_points  # Use linear prediction as target
            
            training_samples.append(features)
        
        if training_samples:
            df = pd.DataFrame(training_samples)
            
            # Append to new data cache
            if os.path.exists(self.new_data_file):
                df_existing = pd.read_csv(self.new_data_file)
                df = pd.concat([df_existing, df], ignore_index=True)
            
            df.to_csv(self.new_data_file, index=False)
            print(f"✅ Added {len(training_samples)} samples from linear models")
            return len(training_samples)
        
        return 0
    
    def extract_features_from_player(self, player):
        """Extract features from player object (from frontend)"""
        return {
            'ep_next': player.get('expectedPoints', 0),
            'ep_this': player.get('expectedPointsThis', 0),
            'form': player.get('form', 0),
            'points_per_game': player.get('pointsPerGame', 0),
            'total_points': player.get('totalPoints', 0),
            'price': player.get('price', 0),
            'selected_by': 0,  # Would need to fetch
            'ict_index': player.get('ictIndex', 0),
            'influence': player.get('influence', 0),
            'creativity': player.get('creativity', 0),
            'threat': player.get('threat', 0),
            'bonus': player.get('bonus', 0),
            'minutes': player.get('minutes', 0),
            'fixture_difficulty_gw1': 3.0,
            'fixture_difficulty_gw2': 3.0,
            'fixture_difficulty_gw3': 3.0,
            'fixture_difficulty_gw4': 3.0,
            'fixture_difficulty_gw5': 3.0,
            'xG': player.get('xG', 0),
            'xA': player.get('xA', 0),
            'xG90': player.get('xG', 0) * 90 / max(player.get('minutes', 1), 1),
            'xA90': player.get('xA', 0) * 90 / max(player.get('minutes', 1), 1),
            'value_per_million': (player.get('pointsPerGame', 0) / max(player.get('price', 1), 1)),
            'ownership_trend': 0.0,
            'team_strength': 3.0,
            'opponent_strength_gw1': 3.0,
            'position_id': player.get('positionId', 3),
        }
    
    def incremental_retrain(self, min_new_samples=100):
        """
        Retrain model incrementally when enough new data is collected
        Uses transfer learning - starts from existing model weights
        """
        metadata = self.load_metadata()
        
        # Check if we have enough new data
        if not os.path.exists(self.new_data_file):
            print("⚠️  No new data to learn from")
            return False
        
        df_new = pd.read_csv(self.new_data_file)
        
        if len(df_new) < min_new_samples:
            print(f"⚠️  Only {len(df_new)} new samples. Need {min_new_samples} for retraining.")
            return False
        
        print(f"🔄 Retraining with {len(df_new)} new samples...")
        
        # Load existing model
        if os.path.exists(self.model_path):
            self.scorer.load_model()
            print("✅ Loaded existing model for transfer learning")
        else:
            self.scorer.build_model()
            print("⚠️  No existing model, training from scratch")
        
        # Prepare new data
        feature_cols = [col for col in df_new.columns if col != 'actual_points']
        X_new = df_new[feature_cols].values
        y_new = df_new['actual_points'].values
        
        # Normalize (use existing scaler or create new)
        from sklearn.preprocessing import StandardScaler
        if self.scorer.feature_scaler:
            X_new_scaled = self.scorer.feature_scaler.transform(X_new)
        else:
            scaler = StandardScaler()
            X_new_scaled = scaler.fit_transform(X_new)
            self.scorer.feature_scaler = scaler
        
        # Fine-tune model (fewer epochs for incremental learning)
        print("🚀 Fine-tuning model...")
        self.scorer.model.fit(
            X_new_scaled, y_new,
            epochs=10,  # Fewer epochs for incremental learning
            batch_size=32,
            verbose=1
        )
        
        # Save updated model
        self.scorer.save_model()
        
        # Update metadata
        metadata['last_retrain'] = datetime.now().isoformat()
        metadata['update_count'] = metadata.get('update_count', 0) + 1
        metadata['total_samples'] = metadata.get('total_samples', 0) + len(df_new)
        self.save_metadata(metadata)
        
        # Clear new data cache (or keep it for next time)
        # df_new.to_csv(self.new_data_file, index=False)  # Keep for accumulation
        
        print(f"✅ Model updated! Total samples learned: {metadata['total_samples']}")
        return True
    
    def online_learning_update(self, player_features, actual_points):
        """
        Online learning - update model immediately with single sample
        Uses gradient descent on single sample (very fast, but less stable)
        """
        if not os.path.exists(self.model_path):
            print("⚠️  No model to update. Train model first.")
            return False
        
        self.scorer.load_model()
        
        # Prepare single sample
        X = np.array([player_features])
        
        if self.scorer.feature_scaler:
            X_scaled = self.scorer.feature_scaler.transform(X)
        else:
            print("⚠️  No scaler found")
            return False
        
        y = np.array([actual_points])
        
        # Single gradient step (online learning)
        self.scorer.model.train_on_batch(X_scaled, y)
        
        # Save updated model
        self.scorer.save_model()
        
        print(f"✅ Model updated with new sample (actual_points: {actual_points})")
        return True


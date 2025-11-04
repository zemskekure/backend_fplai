"""
Neural Network Player Scoring Model for FPL
Replaces linear weighted-sum models with deep learning
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os

class FPLNeuralScorer:
    """
    Neural network model for predicting FPL player points.
    Learns non-linear relationships between features and actual points.
    """
    
    def __init__(self, model_path=None):
        self.model = None
        self.feature_scaler = None
        self.model_path = model_path or 'models/fpl_neural_model.h5'
        self.scaler_path = 'models/feature_scaler.pkl'
        
        # Feature configuration
        self.feature_names = [
            # Core FPL metrics
            'ep_next', 'ep_this', 'form', 'points_per_game', 'total_points',
            'price', 'selected_by', 'ict_index',
            
            # Advanced stats
            'influence', 'creativity', 'threat', 'bonus', 'minutes',
            
            # Fixture difficulty (next 5 GWs weighted)
            'fixture_difficulty_gw1', 'fixture_difficulty_gw2', 
            'fixture_difficulty_gw3', 'fixture_difficulty_gw4', 'fixture_difficulty_gw5',
            
            # Derived metrics
            'xG', 'xA', 'xG90', 'xA90', 'value_per_million',
            
            # Ownership trends
            'ownership_trend',  # Change in ownership over last 3 GWs
            
            # Team context
            'team_strength', 'opponent_strength_gw1',
            
            # Position encoding (one-hot would be better, but for simplicity)
            'position_id',  # 1=GK, 2=DEF, 3=MID, 4=FWD
        ]
        self.num_features = len(self.feature_names)
        
    def build_model(self, input_dim=None):
        """
        Build neural network architecture.
        Architecture: Input -> Dense(128) -> Dropout -> Dense(64) -> Dropout -> Dense(32) -> Output
        """
        if input_dim is None:
            input_dim = self.num_features
            
        model = keras.Sequential([
            layers.Dense(128, activation='relu', input_shape=(input_dim,)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.1),
            
            layers.Dense(1, activation='linear')  # Output: predicted points
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        return model
    
    def prepare_features(self, player, fixtures=None, all_teams=None):
        """
        Extract and prepare features from player data.
        This is the feature engineering step.
        """
        features = []
        
        # Core FPL metrics
        features.append(float(player.get('expectedPoints', 0) or 0))
        features.append(float(player.get('expectedPointsThis', 0) or 0))
        features.append(float(player.get('form', 0) or 0))
        features.append(float(player.get('pointsPerGame', 0) or 0))
        features.append(float(player.get('totalPoints', 0) or 0))
        features.append(float(player.get('price', 0) or 0))
        features.append(float(player.get('selectedBy', 0) or 0))
        features.append(float(player.get('ictIndex', 0) or 0))
        
        # Advanced stats
        features.append(float(player.get('influence', 0) or 0))
        features.append(float(player.get('creativity', 0) or 0))
        features.append(float(player.get('threat', 0) or 0))
        features.append(float(player.get('bonus', 0) or 0))
        features.append(float(player.get('minutes', 0) or 0))
        
        # Fixture difficulty (next 5 GWs)
        if fixtures and all_teams:
            upcoming_fixtures = self._get_upcoming_fixtures(
                player.get('teamId'), fixtures, all_teams, 5
            )
            for i in range(5):
                if i < len(upcoming_fixtures):
                    # Convert difficulty (1-5) to score (5=easy, 1=hard)
                    difficulty = upcoming_fixtures[i].get('difficulty', 3)
                    features.append(float(6 - difficulty))  # Invert so higher = easier
                else:
                    features.append(3.0)  # Default to medium difficulty
        else:
            # Default values if fixtures not available
            features.extend([3.0] * 5)
        
        # Derived metrics
        xg = float(player.get('xG', 0) or 0)
        xa = float(player.get('xA', 0) or 0)
        minutes = float(player.get('minutes', 1) or 1)  # Avoid division by zero
        price = float(player.get('price', 1) or 1)
        ppg = float(player.get('pointsPerGame', 0) or 0)
        
        features.append(xg)
        features.append(xa)
        features.append((xg * 90) / minutes if minutes > 0 else 0)  # xG90
        features.append((xa * 90) / minutes if minutes > 0 else 0)  # xA90
        features.append(ppg / price if price > 0 else 0)  # Value per million
        
        # Ownership trend (simplified - would need historical data for real trend)
        # For now, use current ownership as proxy
        features.append(float(player.get('selectedBy', 0) or 0))
        
        # Team context (simplified - would need team strength ratings)
        # For now, use fixture difficulty as proxy
        if fixtures and all_teams:
            upcoming = self._get_upcoming_fixtures(
                player.get('teamId'), fixtures, all_teams, 5
            )
            avg_difficulty = np.mean([f.get('difficulty', 3) for f in upcoming]) if upcoming else 3.0
            features.append(float(6 - avg_difficulty))  # Team strength proxy
            features.append(float(6 - upcoming[0].get('difficulty', 3)) if upcoming else 3.0)
        else:
            features.extend([3.0, 3.0])
        
        # Position
        position_id = player.get('positionId', 3)  # Default to MID
        features.append(float(position_id))
        
        return np.array(features, dtype=np.float32)
    
    def _get_upcoming_fixtures(self, team_id, fixtures, teams, count=5):
        """Helper to get upcoming fixtures for a team"""
        upcoming = []
        for fixture in fixtures:
            if fixture.get('finished', False):
                continue
            if fixture.get('team_h') == team_id or fixture.get('team_a') == team_id:
                is_home = fixture.get('team_h') == team_id
                opponent_id = fixture.get('team_a') if is_home else fixture.get('team_h')
                difficulty = fixture.get('team_h_difficulty' if is_home else 'team_a_difficulty', 3)
                upcoming.append({
                    'opponent': next((t.get('short_name', '?') for t in teams if t.get('id') == opponent_id), '?'),
                    'isHome': is_home,
                    'difficulty': difficulty
                })
                if len(upcoming) >= count:
                    break
        return upcoming
    
    def predict(self, player_features, normalize=True):
        """
        Predict player points using neural network.
        
        Args:
            player_features: numpy array of features
            normalize: whether to normalize features before prediction
            
        Returns:
            predicted_points: float
        """
        if self.model is None:
            # Try to load existing model
            if os.path.exists(self.model_path):
                self.load_model()
            else:
                # Build and return default prediction
                self.build_model()
                return 5.0  # Default prediction
        
        # Reshape for single prediction
        if len(player_features.shape) == 1:
            player_features = player_features.reshape(1, -1)
        
        # Normalize if scaler available
        if normalize and self.feature_scaler:
            player_features = self.feature_scaler.transform(player_features)
        
        # Predict
        prediction = self.model.predict(player_features, verbose=0)[0][0]
        return float(prediction)
    
    def predict_batch(self, players_features, normalize=True):
        """Predict for multiple players at once"""
        if self.model is None:
            if os.path.exists(self.model_path):
                self.load_model()
            else:
                self.build_model()
                return np.array([5.0] * len(players_features))
        
        features_array = np.array(players_features)
        
        if normalize and self.feature_scaler:
            features_array = self.feature_scaler.transform(features_array)
        
        predictions = self.model.predict(features_array, verbose=0)
        return predictions.flatten()
    
    def save_model(self, model_path=None, scaler_path=None):
        """Save trained model and scaler"""
        if self.model is None:
            raise ValueError("No model to save. Train or load a model first.")
        
        save_path = model_path or self.model_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.model.save(save_path)
        
        if self.feature_scaler:
            scaler_save_path = scaler_path or self.scaler_path
            os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
            with open(scaler_save_path, 'wb') as f:
                pickle.dump(self.feature_scaler, f)
        
        print(f"✅ Model saved to {save_path}")
    
    def load_model(self, model_path=None, scaler_path=None):
        """Load trained model and scaler"""
        load_path = model_path or self.model_path
        scaler_load_path = scaler_path or self.scaler_path
        
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Model not found at {load_path}")
        
        self.model = keras.models.load_model(load_path)
        
        if os.path.exists(scaler_load_path):
            with open(scaler_load_path, 'rb') as f:
                self.feature_scaler = pickle.load(f)
        
        print(f"✅ Model loaded from {load_path}")
        return self.model


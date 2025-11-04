"""
Training script for FPL Neural Network Model
Trains on historical FPL data to learn player point predictions
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from neural_model import FPLNeuralScorer
import os

def load_training_data(data_path='data/historical_fpl_data.csv'):
    """
    Load historical FPL data for training.
    
    Expected CSV format:
    - Columns matching feature_names from neural_model.py
    - Target column: 'actual_points' (points scored in next gameweek)
    """
    if not os.path.exists(data_path):
        print(f"⚠️ Training data not found at {data_path}")
        print("📝 Creating sample training data structure...")
        print("💡 To train properly, you need historical FPL data with:")
        print("   - Player features (ep, form, fixtures, etc.)")
        print("   - Target: actual_points (points scored next GW)")
        return None, None
    
    df = pd.read_csv(data_path)
    
    # Extract features (exclude target)
    feature_cols = [col for col in df.columns if col != 'actual_points']
    X = df[feature_cols].values
    y = df['actual_points'].values
    
    print(f"✅ Loaded {len(X)} training samples with {X.shape[1]} features")
    return X, y

def create_sample_data(output_path='data/historical_fpl_data.csv'):
    """Create sample training data structure (for demonstration)"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Generate synthetic data based on realistic FPL patterns
    np.random.seed(42)
    n_samples = 1000
    
    # Create synthetic features
    data = {
        'ep_next': np.random.normal(5, 2, n_samples),
        'ep_this': np.random.normal(4.5, 2, n_samples),
        'form': np.random.normal(5, 2, n_samples),
        'points_per_game': np.random.normal(4, 1.5, n_samples),
        'total_points': np.random.normal(80, 30, n_samples),
        'price': np.random.uniform(4, 13, n_samples),
        'selected_by': np.random.uniform(0, 60, n_samples),
        'ict_index': np.random.normal(100, 50, n_samples),
        'influence': np.random.normal(50, 25, n_samples),
        'creativity': np.random.normal(50, 25, n_samples),
        'threat': np.random.normal(50, 25, n_samples),
        'bonus': np.random.normal(10, 5, n_samples),
        'minutes': np.random.normal(2500, 800, n_samples),
        'fixture_difficulty_gw1': np.random.uniform(1, 5, n_samples),
        'fixture_difficulty_gw2': np.random.uniform(1, 5, n_samples),
        'fixture_difficulty_gw3': np.random.uniform(1, 5, n_samples),
        'fixture_difficulty_gw4': np.random.uniform(1, 5, n_samples),
        'fixture_difficulty_gw5': np.random.uniform(1, 5, n_samples),
        'xG': np.random.normal(5, 3, n_samples),
        'xA': np.random.normal(3, 2, n_samples),
        'xG90': np.random.normal(0.3, 0.2, n_samples),
        'xA90': np.random.normal(0.2, 0.15, n_samples),
        'value_per_million': np.random.normal(0.5, 0.2, n_samples),
        'ownership_trend': np.random.normal(0, 5, n_samples),
        'team_strength': np.random.uniform(1, 5, n_samples),
        'opponent_strength_gw1': np.random.uniform(1, 5, n_samples),
        'position_id': np.random.choice([1, 2, 3, 4], n_samples),
    }
    
    # Create target (actual_points) with some non-linear relationships
    # Simulate: points = f(ep, form, fixtures, price) + noise
    df = pd.DataFrame(data)
    
    # Non-linear relationship: good form + easy fixture + premium price = more points
    df['actual_points'] = (
        0.3 * df['ep_next'] +
        0.2 * df['form'] +
        0.15 * (6 - df['fixture_difficulty_gw1']) * 2 +
        0.1 * (df['price'] / 10) +
        0.05 * df['xG'] +
        0.05 * df['xA'] +
        np.random.normal(0, 1.5, n_samples)
    )
    
    # Ensure non-negative
    df['actual_points'] = df['actual_points'].clip(lower=0)
    
    df.to_csv(output_path, index=False)
    print(f"✅ Created sample training data at {output_path}")
    print(f"   Samples: {n_samples}")
    print("⚠️  Note: This is synthetic data. For real training, use historical FPL data.")
    
    return df

def train_model(X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
    """Train the neural network model"""
    scorer = FPLNeuralScorer()
    scorer.build_model(input_dim=X_train.shape[1])
    
    # Create scaler for features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    scorer.feature_scaler = scaler
    
    # Train model
    print("\n🚀 Training neural network...")
    history = scorer.model.fit(
        X_train_scaled, y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    # Evaluate
    train_loss = scorer.model.evaluate(X_train_scaled, y_train, verbose=0)
    val_loss = scorer.model.evaluate(X_val_scaled, y_val, verbose=0)
    
    print(f"\n✅ Training complete!")
    print(f"   Train Loss (MSE): {train_loss[0]:.4f}, MAE: {train_loss[1]:.4f}")
    print(f"   Val Loss (MSE): {val_loss[0]:.4f}, MAE: {val_loss[1]:.4f}")
    
    return scorer

def main():
    """Main training pipeline"""
    print("🎯 FPL Neural Network Training Pipeline")
    print("=" * 50)
    
    # Load or create training data
    X, y = load_training_data()
    
    if X is None:
        print("\n📝 Creating sample training data...")
        create_sample_data()
        X, y = load_training_data()
        if X is None:
            print("❌ Failed to load training data")
            return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    print(f"\n📊 Data split:")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Val: {len(X_val)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    # Train model
    scorer = train_model(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)
    
    # Evaluate on test set
    scaler = scorer.feature_scaler
    X_test_scaled = scaler.transform(X_test)
    test_loss = scorer.model.evaluate(X_test_scaled, y_test, verbose=0)
    
    print(f"\n📈 Test Performance:")
    print(f"   Test Loss (MSE): {test_loss[0]:.4f}")
    print(f"   Test MAE: {test_loss[1]:.4f}")
    print(f"   Test MAPE: {test_loss[2]:.2f}%")
    
    # Save model
    scorer.save_model()
    print("\n💾 Model saved successfully!")
    print("   You can now use the API or load the model in your application.")

if __name__ == '__main__':
    main()


"""
Prepare Training Data from Your CSV Files
This script combines your 4 CSV files into the format needed for training
"""

import pandas as pd
import numpy as np
import os

print("🔄 Preparing Training Data from Your CSV Files")
print("=" * 50)

# Load your CSV files
data_dir = 'data'

print("\n📂 Loading your CSV files...")

try:
    # Load each file
    fixtures_df = pd.read_csv(f'{data_dir}/fixtures.csv')
    gameweek_history_df = pd.read_csv(f'{data_dir}/gameweek_history.csv')
    players_current_df = pd.read_csv(f'{data_dir}/players_current.csv')
    transfer_trends_df = pd.read_csv(f'{data_dir}/transfer_trends.csv')
    
    print(f"✅ fixtures.csv: {fixtures_df.shape}")
    print(f"✅ gameweek_history.csv: {gameweek_history_df.shape}")
    print(f"✅ players_current.csv: {players_current_df.shape}")
    print(f"✅ transfer_trends.csv: {transfer_trends_df.shape}")
    
    # Show column names
    print("\n📊 Column names in your files:")
    print(f"\nfixtures.csv columns: {list(fixtures_df.columns[:10])}...")
    print(f"\ngameweek_history.csv columns: {list(gameweek_history_df.columns[:10])}...")
    print(f"\nplayers_current.csv columns: {list(players_current_df.columns[:10])}...")
    print(f"\ntransfer_trends.csv columns: {list(transfer_trends_df.columns[:10])}...")
    
    # Try to combine them intelligently
    print("\n🔧 Attempting to combine data...")
    
    # Start with gameweek_history as it likely has the most training data
    # This is the main file that should have player performance over time
    training_df = gameweek_history_df.copy()
    
    # Try to merge with players_current for additional features
    # Check for common ID columns
    history_id_col = None
    players_id_col = None
    
    for col in ['player_id', 'element', 'id']:
        if col in gameweek_history_df.columns:
            history_id_col = col
        if col in players_current_df.columns:
            players_id_col = col
    
    if history_id_col and players_id_col:
        print(f"   Merging on: {history_id_col} = {players_id_col}")
        training_df = training_df.merge(
            players_current_df,
            left_on=history_id_col,
            right_on=players_id_col,
            how='left',
            suffixes=('', '_player')
        )
        print("✅ Merged with players_current.csv")
    else:
        print("⚠️  Could not merge - using gameweek_history only")
    
    # Check what columns we have
    print(f"\n📊 Combined data shape: {training_df.shape}")
    print(f"📊 Columns: {len(training_df.columns)}")
    
    # Required columns for training
    required_features = [
        'ep_next', 'ep_this', 'form', 'points_per_game', 'total_points',
        'price', 'selected_by', 'ict_index', 'influence', 'creativity',
        'threat', 'bonus', 'minutes', 'fixture_difficulty_gw1',
        'fixture_difficulty_gw2', 'fixture_difficulty_gw3',
        'fixture_difficulty_gw4', 'fixture_difficulty_gw5',
        'xG', 'xA', 'xG90', 'xA90', 'value_per_million',
        'ownership_trend', 'team_strength', 'opponent_strength_gw1', 'position_id'
    ]
    
    print("\n🔍 Checking for required features...")
    
    # Map common column name variations
    column_mapping = {
        'ep_next': ['ep_next', 'expected_points_next', 'exp_points_next', 'expected_points'],
        'ep_this': ['ep_this', 'expected_points_this', 'exp_points_this'],
        'form': ['form', 'form_5', 'form_5gw'],
        'points_per_game': ['points_per_game', 'ppg', 'points_per_gw', 'avg_points'],
        'total_points': ['total_points', 'total_pts', 'points'],
        'price': ['price', 'now_cost', 'cost', 'value'],
        'selected_by': ['selected_by', 'selected_by_percent', 'ownership', 'selected_by_percent'],
        'ict_index': ['ict_index', 'ict', 'ict_score'],
        'influence': ['influence', 'influence_score'],
        'creativity': ['creativity', 'creativity_score'],
        'threat': ['threat', 'threat_score'],
        'bonus': ['bonus', 'bonus_points'],
        'minutes': ['minutes', 'mins', 'minutes_played'],
        'position_id': ['position', 'element_type', 'position_id', 'pos'],
        'actual_points': ['total_points', 'points', 'actual_points', 'gw_points']
    }
    
    # Find matching columns
    found_columns = {}
    for target_col, possible_names in column_mapping.items():
        for col in training_df.columns:
            col_lower = str(col).lower()
            for possible in possible_names:
                if possible.lower() in col_lower or col_lower in possible.lower():
                    found_columns[target_col] = col
                    break
            if target_col in found_columns:
                break
    
    print(f"\n✅ Found {len(found_columns)} matching columns:")
    for target, source in found_columns.items():
        print(f"   {target} ← {source}")
    
    # Create the training data structure
    print("\n🔧 Creating training data format...")
    
    training_data = {}
    
    # Map found columns
    for target_col, source_col in found_columns.items():
        if source_col in training_df.columns:
            # Convert to numeric, fill NaN with 0
            training_data[target_col] = pd.to_numeric(training_df[source_col], errors='coerce').fillna(0)
        elif f'{source_col}_player' in training_df.columns:
            # Try _player suffix
            training_data[target_col] = pd.to_numeric(training_df[f'{source_col}_player'], errors='coerce').fillna(0)
    
    # Fill missing columns with defaults or calculations
    if 'actual_points' not in training_data:
        # Try to use next gameweek's points as target
        # Group by player and shift to get next gameweek's points
        player_id_col = history_id_col or 'player_id'
        points_col = None
        
        for col in ['total_points', 'points', 'gw_points']:
            if col in training_df.columns:
                points_col = col
                break
        
        if points_col and player_id_col in training_df.columns:
            # Sort by player and gameweek, then shift
            if 'gameweek' in training_df.columns:
                training_df_sorted = training_df.sort_values([player_id_col, 'gameweek'])
                training_data['actual_points'] = training_df_sorted.groupby(player_id_col)[points_col].shift(-1).fillna(0).values
            else:
                training_data['actual_points'] = training_df.groupby(player_id_col)[points_col].shift(-1).fillna(0)
            print(f"✅ Created actual_points from next gameweek's {points_col}")
        else:
            print("⚠️  Warning: Could not create actual_points properly")
            print("   Using total_points as target (less accurate)")
            training_data['actual_points'] = training_df.get(points_col or 'total_points', pd.Series([0] * len(training_df)))
    
    # Calculate derived columns
    if 'expected_goals' in training_df.columns and 'minutes' in training_data:
        # Calculate xG90
        if 'xG90' not in training_data:
            minutes = pd.to_numeric(training_data.get('minutes', 0), errors='coerce')
            xg = pd.to_numeric(training_df.get('expected_goals', 0), errors='coerce')
            training_data['xG'] = xg.fillna(0)
            training_data['xG90'] = (xg * 90 / minutes.replace(0, 90)).fillna(0)
            print("✅ Calculated xG and xG90")
    
    if 'expected_assists' in training_df.columns and 'minutes' in training_data:
        # Calculate xA90
        if 'xA90' not in training_data:
            minutes = pd.to_numeric(training_data.get('minutes', 0), errors='coerce')
            xa = pd.to_numeric(training_df.get('expected_assists', 0), errors='coerce')
            training_data['xA'] = xa.fillna(0)
            training_data['xA90'] = (xa * 90 / minutes.replace(0, 90)).fillna(0)
            print("✅ Calculated xA and xA90")
    
    # Calculate value_per_million
    if 'points_per_game' in training_data and 'price' in training_data:
        if 'value_per_million' not in training_data:
            ppg = pd.to_numeric(training_data['points_per_game'], errors='coerce').fillna(0)
            price = pd.to_numeric(training_data['price'], errors='coerce').fillna(1)
            training_data['value_per_million'] = (ppg / price).fillna(0)
            print("✅ Calculated value_per_million")
    
    # Fill missing feature columns with defaults
    defaults = {
        'ep_next': 5.0,
        'ep_this': 4.5,
        'form': 5.0,
        'points_per_game': 4.0,
        'fixture_difficulty_gw1': 3.0,
        'fixture_difficulty_gw2': 3.0,
        'fixture_difficulty_gw3': 3.0,
        'fixture_difficulty_gw4': 3.0,
        'fixture_difficulty_gw5': 3.0,
        'xG': 0.0,
        'xA': 0.0,
        'xG90': 0.0,
        'xA90': 0.0,
        'value_per_million': 0.5,
        'ownership_trend': 0.0,
        'team_strength': 3.0,
        'opponent_strength_gw1': 3.0,
        'position_id': 3.0,  # Default to MID
    }
    
    for col, default_val in defaults.items():
        if col not in training_data:
            training_data[col] = [default_val] * len(training_df)
            print(f"   ⚠️  Using default for {col}: {default_val}")
    
    # Create final dataframe
    final_df = pd.DataFrame(training_data)
    
    # Ensure we have the right number of rows
    n_samples = len(final_df)
    print(f"\n📊 Final training data: {n_samples} samples, {len(final_df.columns)} columns")
    
    # Save
    output_path = f'{data_dir}/historical_fpl_data.csv'
    final_df.to_csv(output_path, index=False)
    
    print(f"\n✅ Training data saved to: {output_path}")
    print(f"   Shape: {final_df.shape}")
    print(f"   Columns: {list(final_df.columns)}")
    
    # Show sample
    print("\n📋 Sample of first few rows:")
    print(final_df.head())
    
    print("\n✅ Ready to train! Run: python train_model.py")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\n💡 Let's try a simpler approach...")
    print("   We'll use gameweek_history.csv as the main file")
    
    # Fallback: use gameweek_history directly
    try:
        df = pd.read_csv(f'{data_dir}/gameweek_history.csv')
        print(f"\n📊 Using gameweek_history.csv directly: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        
        # Save as historical_fpl_data.csv
        output_path = f'{data_dir}/historical_fpl_data.csv'
        df.to_csv(output_path, index=False)
        print(f"\n✅ Saved as: {output_path}")
        print("   ⚠️  You may need to adjust column names in train_model.py")
        print("   Or rename columns in your CSV to match expected names")
        
    except Exception as e2:
        print(f"\n❌ Error loading files: {e2}")
        print("\nPlease check:")
        print("1. CSV files are in backend/data/ folder")
        print("2. Files are valid CSV format")
        print("3. Files have proper column headers")


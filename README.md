# FPL Neural Network Backend

This is the Python backend for the FPL Neural Network Model, replacing the linear weighted-sum models with deep learning.

## Setup

### 1. Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Train the Model (Optional)

If you have historical FPL data:

```bash
python train_model.py
```

This will:
- Load historical data (or create sample data if none exists)
- Train a neural network on player features → actual points
- Save the trained model to `models/fpl_neural_model.h5`

### 3. Start the API Server

```bash
python api.py
```

The API will be available at `http://localhost:5000`

## API Endpoints

### POST `/predict`
Predict points for a single player.

**Request:**
```json
{
  "player": {
    "id": 1,
    "name": "Salah",
    "expectedPoints": 5.2,
    "form": 6.5,
    "price": 12.5,
    ...
  },
  "fixtures": [...],
  "teams": [...]
}
```

**Response:**
```json
{
  "success": true,
  "predicted_points": 6.8,
  "player_id": 1,
  "player_name": "Salah"
}
```

### POST `/score`
Score a player (0-100 scale, similar to your existing models).

**Request:** Same as `/predict`

**Response:**
```json
{
  "success": true,
  "score": 85.5,
  "predicted_points": 6.8,
  "player_id": 1,
  "player_name": "Salah"
}
```

### POST `/compare`
Compare two players for transfer decisions.

**Request:**
```json
{
  "player_out": {...},
  "player_in": {...},
  "fixtures": [...],
  "teams": [...]
}
```

**Response:**
```json
{
  "success": true,
  "player_out": {"id": 1, "name": "Player A", "score": 5.2},
  "player_in": {"id": 2, "name": "Player B", "score": 7.5},
  "improvement": 2.3,
  "recommendation": "transfer"
}
```

### POST `/predict/batch`
Predict for multiple players at once.

## Integration with Frontend

The JavaScript frontend can call these endpoints instead of using linear calculations. See `models/neural-model-integration.js` for integration code.

## Model Architecture

- **Input Layer**: 25 features (ep, form, fixtures, xG, ownership, etc.)
- **Hidden Layer 1**: 128 neurons, ReLU, BatchNorm, Dropout(0.3)
- **Hidden Layer 2**: 64 neurons, ReLU, BatchNorm, Dropout(0.2)
- **Hidden Layer 3**: 32 neurons, ReLU, Dropout(0.1)
- **Output Layer**: 1 neuron (predicted points)

## Features

The model uses 25 features:
- Core FPL metrics (ep, form, points_per_game, price)
- Advanced stats (ICT, xG, xA)
- Fixture difficulty (next 5 GWs)
- Ownership trends
- Team context
- Position encoding

## Training

To train on your own historical data:
1. Create CSV file with columns matching feature names
2. Add target column: `actual_points`
3. Run `python train_model.py`

The model learns non-linear relationships between features and actual points scored.


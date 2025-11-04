"""
Simple test script to verify the API is working
"""

import requests
import json

API_URL = 'http://localhost:5000'

def test_health():
    """Test health endpoint"""
    print("🔍 Testing health endpoint...")
    try:
        response = requests.get(f'{API_URL}/health')
        data = response.json()
        print(f"✅ Health check: {data}")
        return True
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_predict():
    """Test predict endpoint"""
    print("\n🔍 Testing predict endpoint...")
    
    sample_player = {
        'id': 1,
        'name': 'Test Player',
        'expectedPoints': 5.2,
        'expectedPointsThis': 4.8,
        'form': 6.5,
        'pointsPerGame': 5.2,
        'totalPoints': 85,
        'price': 8.5,
        'selectedBy': 15.5,
        'ictIndex': 120,
        'influence': 60,
        'creativity': 55,
        'threat': 65,
        'bonus': 12,
        'minutes': 2000,
        'xG': 8.5,
        'xA': 5.2,
        'teamId': 1,
        'positionId': 3
    }
    
    try:
        response = requests.post(
            f'{API_URL}/predict',
            json={
                'player': sample_player,
                'fixtures': [],
                'teams': []
            }
        )
        data = response.json()
        print(f"✅ Predict: {data}")
        return True
    except Exception as e:
        print(f"❌ Predict failed: {e}")
        return False

def test_score():
    """Test score endpoint"""
    print("\n🔍 Testing score endpoint...")
    
    sample_player = {
        'id': 1,
        'name': 'Test Player',
        'expectedPoints': 5.2,
        'form': 6.5,
        'price': 8.5,
        'teamId': 1,
        'positionId': 3
    }
    
    try:
        response = requests.post(
            f'{API_URL}/score',
            json={
                'player': sample_player,
                'fixtures': [],
                'teams': []
            }
        )
        data = response.json()
        print(f"✅ Score: {data}")
        return True
    except Exception as e:
        print(f"❌ Score failed: {e}")
        return False

def main():
    print("🧪 Testing FPL Neural Network API")
    print("=" * 50)
    
    if not test_health():
        print("\n❌ API is not running. Start it with: python api.py")
        return
    
    test_predict()
    test_score()
    
    print("\n✅ All tests complete!")

if __name__ == '__main__':
    main()


# Step 6: Prepare Your Data for Training

You have 4 CSV files. Let's combine them into the format needed for training!

---

## Quick Method (Recommended)

### Run this command:

```bash
cd "/Users/jancervenka/Documents/FPL AI/backend"
python prepare_training_data.py
```

This script will:
- ✅ Load all 4 CSV files
- ✅ Combine them intelligently
- ✅ Map columns to the right format
- ✅ Create `historical_fpl_data.csv` (ready for training!)

**After it runs, you'll see:**
- ✅ Training data saved to: data/historical_fpl_data.csv
- ✅ Ready to train! Run: python train_model.py

---

## Then Continue to Step 7: Train!

```bash
python train_model.py
```

That's it! 🎉

---

## What the Script Does

The script:
1. Uses `gameweek_history.csv` as the main data (has player performance over time)
2. Merges with `players_current.csv` (adds ep_this, ep_next, form, etc.)
3. Maps columns to match what the model expects
4. Creates the `actual_points` target (points from next gameweek)
5. Fills missing features with reasonable defaults
6. Saves everything as `historical_fpl_data.csv`

---

## If the Script Doesn't Work

If you get errors, the script will show you what columns it found. You can then:
1. Check the column names in your CSV files
2. Rename columns to match what the model expects (see below)
3. Or modify the script to match your column names

---

## Expected Column Names

The model expects these columns (the script maps them automatically):

**Features (25):**
- ep_next, ep_this, form, points_per_game, total_points
- price, selected_by, ict_index
- influence, creativity, threat, bonus, minutes
- fixture_difficulty_gw1 through gw5
- xG, xA, xG90, xA90, value_per_million
- ownership_trend, team_strength, opponent_strength_gw1
- position_id

**Target:**
- actual_points (points scored in next gameweek)

---

## Troubleshooting

**"No module named 'pandas'"**
→ Install: `pip install pandas`

**"File not found"**
→ Make sure you're in the backend folder: `cd "/Users/jancervenka/Documents/FPL AI/backend"`

**Columns don't match**
→ The script will show what it found. Check the output and adjust if needed.

---

## Next Steps After Preparation

Once you see "✅ Training data saved", proceed to:

```bash
python train_model.py
```

This will train your neural network! 🚀


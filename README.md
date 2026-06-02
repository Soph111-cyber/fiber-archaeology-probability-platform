
# Bast Fiber Experimental Archaeology Streamlit Platform

This is a pilot platform for Sophie’s experimental archaeology idea:

> Convert usewear, plant residues, tool morphology, and spatial context into a posterior probability distribution across possible activity types.

## Activity classes

1. Textile-prep
2. Cordage-prep
3. General plant processing

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py`: Streamlit app
- `sample_yellow_river_fiber_data.csv`: synthetic but plausible pilot dataset based on Yellow River bank plants
- `requirements.txt`: required packages

## Important note

The sample data are not real archaeological results. They are a plausible starter dataset for testing the workflow.
Replace them with your own coded experimental observations when available.

Recommended future variables:
- microscopic microfiber counts
- striation orientation measured from image analysis
- surface polish scored by blind observers
- moisture level and retting duration
- tool raw material and edge angle
- distance to hearth/activity area
- co-occurrence with beads, needles, hematite, dyed fibers

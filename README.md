# Olympic Medal Analysis

An end-to-end data analysis and machine learning project exploring Olympic Medal performance from historical datasets.

## Project Structure
- `data/`: Contains the datasets (`athlete_events.csv`, `noc_regions.csv`)
- `notebook/`: Jupyter notebook (`olympics_analysis.ipynb`) for EDA and Model training
- `dashboard/`: Streamlit web application (`app.py`, `preprocessor.py`, `helper.py`)
- `images/`: Saved visualizations
- `reports/`: Exported reports or metadata

## How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Streamlit Dashboard**:
   ```bash
   cd dashboard
   streamlit run app.py
   ```

3. **Explore Jupyter Notebook**:
   ```bash
   jupyter notebook notebook/olympics_analysis.ipynb
   ```

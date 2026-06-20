import nbformat as nbf

nb = nbf.v4.new_notebook()

# Markdown and Code Cells
cells = [
    nbf.v4.new_markdown_cell("# Olympic Medal Analysis\nThis notebook covers the Exploratory Data Analysis and Machine Learning modeling for the Olympic Medal Analysis project."),
    nbf.v4.new_markdown_cell("## 1. Data Preprocessing"),
    nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

import warnings
warnings.filterwarnings('ignore')

# Load Datasets
try:
    athlete_events = pd.read_csv('../data/athlete_events.csv')
    noc_regions = pd.read_csv('../data/noc_regions.csv')
except FileNotFoundError:
    print("Please make sure the datasets are present in the 'data' directory.")"""),
    nbf.v4.new_code_cell("""# Merge NOC region data
df = athlete_events.merge(noc_regions, on='NOC', how='left')
df.head()"""),
    nbf.v4.new_code_cell("""# Keep only those who won a medal for medal-specific analysis
medals = df[df['Medal'].notna()].copy()
# Convert year to integer (though it usually is)
medals['Year'] = medals['Year'].astype(int)
df['Year'] = df['Year'].astype(int)

# Create medal count dummy variables if needed (e.g., for aggregations)
medals = pd.concat([medals, pd.get_dummies(medals['Medal'])], axis=1)
medals.head()"""),
    nbf.v4.new_markdown_cell("## 2. Exploratory Data Analysis"),
    nbf.v4.new_markdown_cell("### 1. Top Countries by Total Medals"),
    nbf.v4.new_code_cell("""top_countries = medals['region'].value_counts().head(10)
plt.figure(figsize=(10,6))
sns.barplot(x=top_countries.values, y=top_countries.index, palette='viridis')
plt.title('Top 10 Countries by Total Medals')
plt.xlabel('Total Medals')
plt.ylabel('Country')
plt.show()"""),
    nbf.v4.new_markdown_cell("### 2. Medal Count by Year"),
    nbf.v4.new_code_cell("""medals_by_year = medals.groupby('Year').size().reset_index(name='Medal Count')
plt.figure(figsize=(12,6))
sns.lineplot(data=medals_by_year, x='Year', y='Medal Count', marker='o')
plt.title('Medal Count Over Olympic Years')
plt.xlabel('Year')
plt.ylabel('Total Medals Awarded')
plt.grid(True)
plt.show()"""),
    nbf.v4.new_markdown_cell("### 3. Gold Medal Leaders"),
    nbf.v4.new_code_cell("""gold_medals = medals[medals['Medal'] == 'Gold']
top_gold = gold_medals['region'].value_counts().head(10)
plt.figure(figsize=(10,6))
sns.barplot(x=top_gold.values, y=top_gold.index, palette='magma')
plt.title('Top 10 Countries by Gold Medals')
plt.xlabel('Gold Medals')
plt.ylabel('Country')
plt.show()"""),
    nbf.v4.new_markdown_cell("### 4. Country Ranking Trend (USA, China, Russia, Great Britain, Germany)"),
    nbf.v4.new_code_cell("""target_countries = ['USA', 'China', 'Russia', 'UK', 'Germany']
trend_df = medals[medals['region'].isin(target_countries)].groupby(['Year', 'region']).size().reset_index(name='Medals')
plt.figure(figsize=(12,6))
sns.lineplot(data=trend_df, x='Year', y='Medals', hue='region', marker='o')
plt.title('Medal Trend for Selected Countries')
plt.xlabel('Year')
plt.ylabel('Medal Count')
plt.grid(True)
plt.show()"""),
    nbf.v4.new_markdown_cell("### 5. Sport-wise Dominance (Heatmap)"),
    nbf.v4.new_code_cell("""top_sports = medals['Sport'].value_counts().head(10).index
top_countries_sport = medals['region'].value_counts().head(10).index
heatmap_data = medals[(medals['Sport'].isin(top_sports)) & (medals['region'].isin(top_countries_sport))]
heatmap_pivot = pd.crosstab(heatmap_data['region'], heatmap_data['Sport'])
plt.figure(figsize=(12,8))
sns.heatmap(heatmap_pivot, cmap='Blues', annot=True, fmt='d')
plt.title('Sport-wise Dominance of Top Countries')
plt.show()"""),
    nbf.v4.new_markdown_cell("### 6. Medal Distribution (Pie Chart)"),
    nbf.v4.new_code_cell("""medal_dist = medals['Medal'].value_counts()
plt.figure(figsize=(8,8))
plt.pie(medal_dist, labels=medal_dist.index, autopct='%1.1f%%', colors=['#FFD700', '#C0C0C0', '#cd7f32'])
plt.title('Distribution of Medals (Gold, Silver, Bronze)')
plt.show()"""),
    nbf.v4.new_markdown_cell("### 7. Top Sports by Medal Count"),
    nbf.v4.new_code_cell("""top_sports_dist = medals['Sport'].value_counts().head(15)
plt.figure(figsize=(12,6))
sns.barplot(x=top_sports_dist.values, y=top_sports_dist.index, palette='crest')
plt.title('Top 15 Sports by Total Medals Awarded')
plt.xlabel('Medals')
plt.ylabel('Sport')
plt.show()"""),
    nbf.v4.new_markdown_cell("### 8. Gender Participation"),
    nbf.v4.new_code_cell("""gender_dist = df.groupby(['Year', 'Sex']).size().unstack().fillna(0)
gender_dist.plot(kind='bar', stacked=True, figsize=(14,6), color=['pink', 'blue'])
plt.title('Gender Participation Over Years')
plt.xlabel('Year')
plt.ylabel('Number of Athletes')
plt.show()"""),
    nbf.v4.new_markdown_cell("### 9. Medals Per Capita (Proxy Calculation)"),
    nbf.v4.new_markdown_cell("Since we don't have population data, let's normalize by *participation* (athletes sent) as an alternative efficiency metric."),
    nbf.v4.new_code_cell("""participation = df.groupby('region')['Name'].nunique().reset_index(name='Total Athletes')
medal_counts = medals.groupby('region').size().reset_index(name='Total Medals')
efficiency = pd.merge(participation, medal_counts, on='region')
efficiency['Medals Per Athlete'] = efficiency['Total Medals'] / efficiency['Total Athletes']
top_eff = efficiency[efficiency['Total Athletes'] > 50].sort_values('Medals Per Athlete', ascending=False).head(10)
plt.figure(figsize=(10,6))
sns.barplot(data=top_eff, x='Medals Per Athlete', y='region', palette='rocket')
plt.title('Top 10 Countries by Efficiency (Medals per Athlete) - Min 50 Athletes')
plt.show()"""),
    nbf.v4.new_markdown_cell("### 10. Olympic Host Effect (Example: USA, China, UK)"),
    nbf.v4.new_code_cell("""# For this we need a host city mapping. Here is a small mock subset for demonstration.
hosts = {1996: 'USA', 2008: 'China', 2012: 'UK', 2000: 'Australia'}
host_df = medals.copy()
host_df['Is_Host'] = host_df.apply(lambda row: 1 if row['Year'] in hosts and hosts[row['Year']] == row['region'] else 0, axis=1)

host_performance = host_df[host_df['region'].isin(['USA', 'China', 'UK', 'Australia'])].groupby(['Year', 'region', 'Is_Host']).size().reset_index(name='Medals')
plt.figure(figsize=(12,6))
sns.scatterplot(data=host_performance, x='Year', y='Medals', hue='region', style='Is_Host', s=150)
plt.title('Medal Performance (Star indicates Host Year)')
plt.grid(True)
plt.show()"""),
    nbf.v4.new_markdown_cell("## 3. Machine Learning Extension"),
    nbf.v4.new_markdown_cell("We will predict `Total_Medals` for a country in a given year. \n\nFeatures:\n- Previous Medals (Lagged feature)\n- Athletes Count\n- Sports Participated"),
    nbf.v4.new_code_cell("""from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Feature Engineering
agg_df = df.groupby(['Year', 'region']).agg(
    Athletes_Count=('ID', 'nunique'),
    Sports_Participated=('Sport', 'nunique')
).reset_index()

country_medals = df[df['Medal'].notna()].groupby(['Year', 'region']).size().reset_index(name='Total_Medals')
ml_df = pd.merge(agg_df, country_medals, on=['Year', 'region'], how='left').fillna(0)

# Create Previous Medals feature
ml_df = ml_df.sort_values(by=['region', 'Year'])
ml_df['Previous_Medals'] = ml_df.groupby('region')['Total_Medals'].shift(1).fillna(0)

# We will use data after 1960 for more consistency
ml_data = ml_df[ml_df['Year'] >= 1960].copy()

X = ml_data[['Athletes_Count', 'Sports_Participated', 'Previous_Medals']]
y = ml_data['Total_Medals']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")"""),
    nbf.v4.new_code_cell("""# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
    "XGBoost": XGBRegressor(random_state=42, n_estimators=100)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"{name} -> RMSE: {rmse:.2f}, R2: {r2:.2f}")"""),
    nbf.v4.new_code_cell("""# Save the best model and features list for the Streamlit dashboard
import joblib
import os

# Create models directory if it doesn't exist
os.makedirs('../models', exist_ok=True)

best_model = models['Random Forest'] # Using RF as an example of a solid model
joblib.dump(best_model, '../models/rf_model.pkl')
print("Model saved to '../models/rf_model.pkl'")
""")
]

nb.cells.extend(cells)

with open('notebook/olympics_analysis.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("Notebook created successfully.")

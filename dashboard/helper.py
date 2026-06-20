import pandas as pd

def get_filtered_data(medals_df, selected_year, selected_country, selected_sport, selected_medal):
    df = medals_df.copy()
    if selected_year != 'All':
        df = df[df['Year'] == int(selected_year)]
    if selected_country != 'All':
        df = df[df['region'] == selected_country]
    if selected_sport != 'All':
        df = df[df['Sport'] == selected_sport]
    if selected_medal != 'All':
        df = df[df['Medal'] == selected_medal]
    return df

def get_kpis(df):
    total_medals = df.shape[0]
    gold_medals = df[df['Medal'] == 'Gold'].shape[0]
    countries_participated = df['region'].nunique()
    sports_included = df['Sport'].nunique()
    return total_medals, gold_medals, countries_participated, sports_included

def get_medal_tally(df):
    medal_tally = df.groupby('region')[['Gold', 'Silver', 'Bronze']].sum().reset_index()
    medal_tally['Total'] = medal_tally['Gold'] + medal_tally['Silver'] + medal_tally['Bronze']
    medal_tally = medal_tally.sort_values('Total', ascending=False).reset_index(drop=True)
    return medal_tally

def get_medal_trend(df):
    return df.groupby('Year').size().reset_index(name='Medals')

def get_top_sports(df, top_n=10):
    counts = df['Sport'].value_counts().head(top_n).reset_index()
    counts.columns = ['Sport', 'count']
    return counts

def get_sport_dominance(df):
    top_sports = df['Sport'].value_counts().head(10).index
    top_countries = df['region'].value_counts().head(10).index
    heatmap_data = df[(df['Sport'].isin(top_sports)) & (df['region'].isin(top_countries))]
    pivot_df = pd.crosstab(heatmap_data['region'], heatmap_data['Sport'])
    return pivot_df

def get_country_comparison(df, country1, country2):
    comparison_df = df[df['region'].isin([country1, country2])]
    trend = comparison_df.groupby(['Year', 'region']).size().reset_index(name='Medals')
    return trend

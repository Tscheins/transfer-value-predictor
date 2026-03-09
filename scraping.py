# import libraries
import pandas as pd
import requests
from bs4 import BeautifulSoup

# ----------------- Scraping Fbref -----------------

# fbref table link
url_df = 'https://fbref.com/en/comps/Big5/stats/players/Big-5-European-Leagues-Stats'
# Add headers to avoid 403 error
headers = {'User-Agent': 'Mozilla/5.0'}
df_fb = pd.read_html(requests.get(url_df).text.replace('<!--','').replace('-->',''))
print(df_fb)

# ----------------- Cleaning Fbref -----------------

# Select second table
df_second_table = df_fb[1]

# Delete header
df_second_table.columns = df_second_table.columns.droplevel()

# Delete first row
df_second_table = df_second_table.drop(df_second_table.columns[0], axis=1)

# Show column names
print(df_second_table.columns)

# Delete last column
df_second_table = df_second_table.drop(df_second_table.columns[-1], axis=1)

# Delete duplicate columns
df_third_table_witout_doubles = df_second_table.loc[:, ~df_second_table.columns.duplicated()]
df_second_table = df_third_table_witout_doubles

# Show column names
print(df_second_table.columns)

# In column "Age" delete everything after the first 2 characters
df_second_table['Age'] = df_second_table['Age'].str[:2]

# Drop columns "Nation", "Squad", "Born", "G+A-PK" and "xG+xAG"
df_second_table = df_second_table.drop('Nation', axis=1)
df_second_table = df_second_table.drop('Squad', axis=1)
df_second_table = df_second_table.drop('G+A-PK', axis=1)
df_second_table = df_second_table.drop('xG+xAG', axis=1)
df_second_table = df_second_table.drop('Born', axis=1)

# Only keep rows that have the value "FW", "MF,FW" or "FW,MF" in the column "Pos"
df_second_table = df_second_table[df_second_table['Pos'].isin(['FW', 'MF,FW', 'FW,MF',])]

# Drop column "Pos"
df_second_table = df_second_table.drop('Pos', axis=1)

# Display the second table
print(df_second_table)

# Delete rows that start with "Player"
df_second_table = df_second_table[~df_second_table['Player'].str.contains('Player')]

# In column "Comp" only keep the first part before the space
df_second_table['Comp'] = df_second_table['Comp'].str.split(' ').str[0]

# Show the second table again
print(df_second_table)

# ----------------- Scraping Transfermarkt -----------------

PlayersList = []
ValuesList = []

# Go through all competitions / GB1 = Premier League /IT1 = Serie A / L1 = Bundesliga / ES1 = La Liga / FR1 = Ligue 1
for comp in ['GB1', 'IT1', 'ES1', 'L1', 'FR1']:

    # Go through all 4 pages
    for i in range(1, 4):
        url_tm = 'https://www.transfermarkt.de/premier-league/marktwerte/wettbewerb/'+ comp +'/pos/Sturm/detailpos/0/altersklasse/alle/plus/1/galerie/0/page/' + str(i)
        page = requests.get(url_tm, headers=headers)
        soup = BeautifulSoup(page.content, 'html.parser')

        # Find players and values
        players = soup.find_all('img', {"class": 'bilderrahmen-fixed lazy lazy'})
        values = soup.find_all('td', class_='rechts hauptlink')

        # Clean data
        for i in range(0, len(players)):
            PlayersList.append(players[i].get('alt'))

        for i in range(0, len(values)):
            ValuesList.append(values[i].text)

# Create DataFrame
df_tf = pd.DataFrame(list(zip(PlayersList, ValuesList)), columns=['Player', 'Value'])


# Display the entire DataFrame
print(df_tf)

# ----------------- Cleaning Transfermarkt -----------------

# Clean values in column "Value"
df_tf['Value'] = df_tf['Value'].str.replace('€', '')
df_tf['Value'] = df_tf['Value'].str.replace('Mio.', '0000')
df_tf['Value'] = df_tf['Value'].str.replace('Tsd.', '000')
df_tf['Value'] = df_tf['Value'].str.replace(' ', '')
df_tf['Value'] = df_tf['Value'].str.replace(',', '')

# Convert all special characters in the "Player" column to the nearest ASCII equivalent in both DataFrames
df_second_table['Player'] = df_second_table['Player'].str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
df_tf['Player'] = df_tf['Player'].str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')

# Display the DataFrame
print(df_tf)

# ----------------- Merging DataFrames -----------------

# merge dataframes
df_merged = pd.merge(df_second_table, df_tf, on='Player', how='left')

# Replace NaN values with 0
df_merged = df_merged.fillna(0)

# Delete rows with Value 0
df_merged = df_merged[df_merged['Value'] != 0]

# Delete duplicate rows
df_merged = df_merged.drop_duplicates(subset='Player')

# Drop column "Player"
df_merged = df_merged.drop('Player', axis=1)

# Convert values to integer and float
df_merged['Value'] = df_merged['Value'].astype(int)
df_merged['MP'] = df_merged['MP'].astype(int)
df_merged['Starts'] = df_merged['Starts'].astype(int)
df_merged['Min'] = df_merged['Min'].astype(int)
df_merged['Gls'] = df_merged['Gls'].astype(int)
df_merged['Ast'] = df_merged['Ast'].astype(int)
df_merged['PK'] = df_merged['PK'].astype(int)
df_merged['PKatt'] = df_merged['PKatt'].astype(int)
df_merged['CrdY'] = df_merged['CrdY'].astype(int)
df_merged['CrdR'] = df_merged['CrdR'].astype(int)
df_merged['xG'] = df_merged['xG'].astype(float)
df_merged['npxG'] = df_merged['npxG'].astype(float)
df_merged['xAG'] = df_merged['xAG'].astype(float)
df_merged['npxG+xAG'] = df_merged['npxG+xAG'].astype(float)
df_merged['PrgC'] = df_merged['PrgC'].astype(int)
df_merged['PrgP'] = df_merged['PrgP'].astype(int)
df_merged['PrgR'] = df_merged['PrgR'].astype(int)
df_merged['G-PK'] = df_merged['G-PK'].astype(int)
df_merged['Age'] = df_merged['Age'].astype(int)
df_merged['90s'] = df_merged['90s'].astype(float)
df_merged['G+A'] = df_merged['G+A'].astype(int)

# Convert "Comp" into categorical value / One-Hot-Encoding
df_merged = pd.get_dummies(df_merged, columns=['Comp'])

# Display the DataFrame
print(df_merged)

# ----------------- Export DataFrames -----------------

# Save DataFrame in jsonl format and save file in folder "downloads"
df_merged.to_json('downloads/file.jl', orient='records', lines=True)
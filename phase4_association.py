import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


data = pd.read_csv("delhi_clustered.csv")



data['PM_Category'] = pd.cut(
    data['PM2.5'],
    bins=[0, 100, 200, 500],
    labels=['Low_PM', 'Moderate_PM', 'High_PM']
)

data['Wind_Category'] = pd.cut(
    data['WindSpeed'],
    bins=[0, 3, 7, 20],
    labels=['Low_Wind', 'Medium_Wind', 'High_Wind']
)

data['Humidity_Category'] = pd.cut(
    data['Humidity'],
    bins=[0, 50, 70, 100],
    labels=['Low_Humidity', 'Moderate_Humidity', 'High_Humidity']
)


data['Temp_Category'] = pd.cut(
    data['Temperature'],
    bins=[0, 20, 35, 60],
    labels=['Cold', 'Warm', 'Hot']
)



df_rules = data[['PM_Category', 'Wind_Category', 
                 'Humidity_Category', 'Temp_Category']]


df_encoded = pd.get_dummies(df_rules)



frequent_itemsets = apriori(df_encoded, min_support=0.1, use_colnames=True)

rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)

# Pruning: Remove redundant rules with lift <= 1 and sort by lift
rules_pruned = rules[rules['lift'] > 1.0].sort_values(['lift', 'confidence'], ascending=False)

# Additional pruning: Keep only rules with conviction > 1 (strong implication)
if 'conviction' not in rules_pruned.columns:
    rules_pruned['conviction'] = (1 - rules_pruned['consequent support']) / (1 - rules_pruned['confidence'])

rules_pruned = rules_pruned[rules_pruned['conviction'] > 1.2]

print("Association Rules Found (After Pruning):\n")

if len(rules_pruned) > 0:
    print(rules_pruned[['antecedents', 'consequents', 'support', 'confidence', 'lift', 'conviction']])
else:
    print("No significant patterns found after pruning.")

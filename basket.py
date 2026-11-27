import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# 1. Raw Data: Simulated supermarket checkout baskets
baskets = [
    ['Bread', 'Milk', 'Eggs'],
    ['Bread', 'Diapers', 'Beer', 'Eggs'],
    ['Milk', 'Diapers', 'Beer', 'Cola'],
    ['Bread', 'Milk', 'Diapers', 'Beer'],
    ['Bread', 'Milk', 'Diapers', 'Cola'],
    ['Bread', 'Milk', 'Eggs'],
    ['Beer', 'Diapers', 'Crisps'],
    ['Bread', 'Butter', 'Milk']
]

# 2. Data Preprocessing (One-Hot Encoding)
# Data mining algorithms require structured, tabular data
te = TransactionEncoder()
te_array = te.fit(baskets).transform(baskets)
df = pd.DataFrame(te_array, columns=te.columns_)

print("--- Encoded Transaction Matrix ---")
print(df.astype(int))  # Printed as 1s and 0s for classroom readability
print("\n")

# 3. Data Mining: Find frequent itemsets using the Apriori algorithm
# min_support=0.3 means the item(s) must appear in at least 30% of all baskets
frequent_itemsets = apriori(df, min_support=0.3, use_colnames=True)

print("--- Frequent Itemsets (Support >= 30%) ---")
print(frequent_itemsets)
print("\n")

# 4. Pattern Evaluation: Generate "If -> Then" Association Rules
# min_threshold=0.7 means the rule must be right at least 70% of the time
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)

# Filter columns to keep the output clean for students
clean_rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]

print("--- Discovered Association Rules ---")
print(clean_rules.to_string(index=False))

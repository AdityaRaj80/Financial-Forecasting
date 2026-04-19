import pandas as pd

# Read baselines
baselines_df = pd.read_csv('results/corrected_baselines_g5_20260413_2207.csv')

# Read Transformer and TimesNet
tf_tn_df = pd.read_csv('results/transformer_timesnet_20260414_1605.csv')

# Combine them
# Both should have: model, stock, requested_horizon, mae, mse, r2
combined = pd.concat([baselines_df, tf_tn_df], ignore_index=True)

# Pivot table by horizon and model 
# Let's create a nice pivot table for the user
pivot = pd.pivot_table(combined, values=['mae', 'mse', 'r2'], index=['model', 'stock'], columns=['requested_horizon'])

with pd.ExcelWriter('results/FNSPID_All_Models_MultiHorizon.xlsx') as writer:
    # Save raw combined data
    combined.to_excel(writer, sheet_name='Raw Data', index=False)
    
    # Save pivot
    pivot.to_excel(writer, sheet_name='Pivot Table')
    
print('Saved results/FNSPID_All_Models_MultiHorizon.xlsx')

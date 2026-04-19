import pandas as pd
import os
import glob

# 1. Read Authors Data
path_authors = r'../../FNSPID_Financial_News_Dataset/dataset_test/merged_eval_data_5.csv'
authors_df = pd.read_csv(path_authors)
# Filter nonsentiment
authors_df = authors_df[authors_df['If_sentiment'] == 'nonsentiment']

# 2. Read Our Data
our_files = glob.glob('results/transformer_timesnet_*.csv')
our_file = max(our_files, key=os.path.getmtime)
our_df = pd.read_csv(our_file)
# Filter H=3
our_df = our_df[our_df['requested_horizon'] == 3]

# 3. Build Comparison Rows
rows = []
for stock in ['KO', 'AMD', 'TSM', 'GOOG', 'WMT']:
    # Get Author TimesNet
    auth_row = authors_df[authors_df['Stock_symbol'] == stock]
    if not auth_row.empty:
        auth_tn_mae = auth_row['TimesNet_MAE'].values[0]
        auth_tn_mse = auth_row['TimesNet_MSE'].values[0]
        auth_tf_mae = auth_row['Transformer_MAE'].values[0]
        auth_tf_mse = auth_row['Transformer_MSE'].values[0]
    else:
        continue
        
    # Get Our TimesNet
    our_tn_row = our_df[(our_df['stock'] == stock) & (our_df['model'] == 'TimesNet')]
    our_tn_mae = our_tn_row['mae'].values[0] if not our_tn_row.empty else None
    our_tn_mse = our_tn_row['mse'].values[0] if not our_tn_row.empty else None

    # Get Our Transformer
    our_tf_row = our_df[(our_df['stock'] == stock) & (our_df['model'] == 'Transformer')]
    our_tf_mae = our_tf_row['mae'].values[0] if not our_tf_row.empty else None
    our_tf_mse = our_tf_row['mse'].values[0] if not our_tf_row.empty else None

    rows.append({
        'Stock': stock,
        'Model': 'TimesNet',
        'Authors MAE': auth_tn_mae,
        'Our Repl MAE': our_tn_mae,
        'Δ MAE': our_tn_mae - auth_tn_mae if our_tn_mae else None,
        'Authors MSE': auth_tn_mse,
        'Our Repl MSE': our_tn_mse,
    })
    rows.append({
        'Stock': '',
        'Model': 'Transformer',
        'Authors MAE': auth_tf_mae,
        'Our Repl MAE': our_tf_mae,
        'Δ MAE': our_tf_mae - auth_tf_mae if our_tf_mae else None,
        'Authors MSE': auth_tf_mse,
        'Our Repl MSE': our_tf_mse,
    })

comp_df = pd.DataFrame(rows)
comp_df.to_excel('results/FNSPID_Transformer_TimesNet_Comparison.xlsx', index=False)
print('Excel created: results/FNSPID_Transformer_TimesNet_Comparison.xlsx')

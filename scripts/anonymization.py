
import pandas as pd
ROOT = r'D:\Github\PDPhenSSD'


df = pd.read_csv(f'{ROOT}/results/self_results/self_snippets_contrast_clusters_pos.csv')
# retain only first 50 rows
df = df.head(50)
# anonymize full essay texts
df['essay_text'] = 'REDACTED'
# save
df.to_csv(f'{ROOT}/results/self_results/self_snippets_contrast_clusters_pos.csv', index=False)

df = pd.read_csv(f'{ROOT}/results/self_results/self_snippets_contrast_clusters_neg.csv')
df = df.head(50)
df['essay_text'] = 'REDACTED'
df.to_csv(f'{ROOT}/results/self_results/self_snippets_contrast_clusters_neg.csv', index=False)


df = pd.read_csv(f'{ROOT}/results/time_results/df_cluster_snippets_neg.csv')
df = df.head(50)
df['essay_text'] = 'REDACTED'
df.to_csv(f'{ROOT}/results/time_results/df_cluster_snippets_neg.csv', index=False)

df = pd.read_csv(f'{ROOT}/results/time_results/df_cluster_snippets_pos.csv')
df = df.head(50)
df['essay_text'] = 'REDACTED'
df.to_csv(f'{ROOT}/results/time_results/df_cluster_snippets_pos.csv', index=False)


df = pd.read_csv(f'{ROOT}/results/time_results/df_with_distances.csv')
df['text'] = 'REDACTED'
df.to_csv(f'{ROOT}/results/time_results/df_with_distances.csv', index=False)

df = pd.read_csv(f'{ROOT}/results/self_results/df_with_distances.csv')
df['text'] = 'REDACTED'
df.to_csv(f'{ROOT}/results/self_results/df_with_distances.csv', index=False)
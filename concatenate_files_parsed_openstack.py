import pandas as pd
import os

# Concatenate the outputs of the three parsed files for the OpenStack dataset.

output_dir = 'result/OpenStack/'

files_with_label = [
    ('openstack_normal1.log_structured.csv', 0),  
    ('openstack_normal2.log_structured.csv', 0),
    ('openstack_abnormal.log_structured.csv', 1), 
]

dfs = []
for file_name, label in files_with_label:
    path = os.path.join(output_dir, file_name)
    df = pd.read_csv(path)
    df['Label'] = label    
    df['SourceFile'] = file_name  
    dfs.append(df)

df_all = pd.concat(dfs, ignore_index=True)


df_all['Datetime'] = pd.to_datetime(df_all['Date'] + ' ' + df_all['Time'])
df_all = df_all.sort_values('Datetime').reset_index(drop=True)

df_all.to_csv(os.path.join(output_dir, 'openstack_structured.csv'),
              index=False)


template_files = [
    'openstack_normal1.log_templates.csv',
    'openstack_normal2.log_templates.csv',
    'openstack_abnormal.log_templates.csv',
]

tfs = []
for file_name in template_files:
    path = os.path.join(output_dir, file_name)
    df_t = pd.read_csv(path)
    tfs.append(df_t)

df_templates_all = pd.concat(tfs, ignore_index=True)

df_templates_all = (
    df_templates_all
    .groupby(['EventId', 'EventTemplate'], as_index=False)['Occurrences']
    .sum()
)

df_templates_all.to_csv(os.path.join(output_dir, 'openstack_templates.csv'),
                        index=False)

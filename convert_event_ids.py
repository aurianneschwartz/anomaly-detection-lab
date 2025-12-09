import pandas as pd
import os

def convert_hashes_to_ids(directory, log_filename):
    """
    This function takes a directory and a log file name as input.
    It converts hashed EventId values into simple and more readable labels (E1, E2, ...).
    The output files are the input files with the EventIds converted.
    """
    structured_file = os.path.join(directory, f'{log_filename}_structured.csv')
    templates_file = os.path.join(directory, f'{log_filename}_templates.csv')

    if not os.path.exists(structured_file):
        print(f"Error : the file {structured_file} does not exist.")
        return
    
    if not os.path.exists(templates_file):
        print(f"Error : the file {templates_file} does not exist.")
        return

    df_data = pd.read_csv(structured_file)
    df_templates = pd.read_csv(templates_file)

    df_templates = df_templates.sort_values(by='Occurrences', ascending=False).reset_index(drop=True)

    df_templates['EventId_Simple'] = ['E' + str(i+1) for i in range(len(df_templates))]

    id_map = dict(zip(df_templates['EventId'], df_templates['EventId_Simple']))
    df_data['EventId'] = df_data['EventId'].map(id_map)
    

    df_templates['EventId'] = df_templates['EventId_Simple']
    df_templates = df_templates[['EventId', 'EventTemplate', 'Occurrences']]

    df_data.to_csv(structured_file, index=False)
    df_templates.to_csv(templates_file, index=False)
    

if __name__ == "__main__":
    
    convert_hashes_to_ids(directory='result/HDFS_v1/', log_filename='HDFS_2M.log')
    convert_hashes_to_ids(directory='result/OpenStack/', log_filename='openstack')



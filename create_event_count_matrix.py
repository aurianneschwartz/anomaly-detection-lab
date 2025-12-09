import pandas as pd
from datetime import timedelta
import re

# for HDFS_v1, sequence = BlockId 
def create_matrix_hdfs(structured_file, label_file, output_file):
    """
    This function takes as input the structured log file, the label file, and the output file. 
    It generates the event matrix for the HDFS_v1 dataset, using BlockIds as the sequence identifiers.
    """
    df = pd.read_csv(structured_file)
    
    # step 1 : extraction of Blockids in the column Content with a regex
    df['BlockId'] = df['Content'].str.extract(r'(blk_-?\d+)')
    df = df.dropna(subset=['BlockId'])
    
    # step 2 : creation of the matrix with the use of crosstab function
    matrix = pd.crosstab(df['BlockId'], df['EventId'])
    sorted_cols = sorted(matrix.columns, key=lambda x: int(x[1:]))
    matrix = matrix.reindex(columns=sorted_cols)


    # step 3 : adding the labels  (1 = Anomaly or 0 = Normal)
    df_labels = pd.read_csv(label_file)
    df_final = matrix.merge(df_labels, on='BlockId', how='inner')   
    df_final['Label'] = df_final['Label'].apply(lambda x: 1 if x == 'Anomaly' else 0)

    df_final.to_csv(output_file, index=False)


# for OpenStack, sequence = sliding windows

def create_matrix_openstack(structured_file, output_file, window_size_min, step_size_min):
    """
    This function takes as input the structured log file, the output file, as well as the window size and step size.
    It generates the event matrix for the OpenStack dataset by using sliding time windows as the sequence units.
    """
    df = pd.read_csv(structured_file)
    df['Datetime'] = pd.to_datetime(df['Datetime'])

    all_events = df['EventId'].unique()
    sorted_events = sorted(all_events, key=lambda x: int(re.search(r'\d+', x).group()))

    # step 1 : define the global time range and the window / step durations
    start_time = df['Datetime'].min()
    end_time = df['Datetime'].max()
    
    window_delta = timedelta(minutes=window_size_min)
    step_delta = timedelta(minutes=step_size_min)

    # step 2 : iterate over the time axis with sliding windows
    matrix_rows = []
    
    current_start = start_time
    while current_start < end_time:
        current_end = current_start + window_delta
        
        # select all logs that fall inside the current window
        mask = (df['Datetime'] >= current_start) & (df['Datetime'] < current_end)
        window_logs = df.loc[mask]
        
        if not window_logs.empty:
            counts = window_logs['EventId'].value_counts()
      
            row = {event: 0 for event in sorted_events}
            
            for event, count in counts.items():
                row[event] = count
            
            # here we assign the label of the window : 1 if at least one anomaly in the window.
            row['Label'] = window_logs['Label'].max()
            row['Start_Time'] = current_start
            row['End_Time'] = current_end
            
            matrix_rows.append(row)
 
        # move the window forward by the step size
        current_start += step_delta

    df_final = pd.DataFrame(matrix_rows)
    cols = ['Start_Time', 'End_Time'] + sorted_events + ['Label']
    cols = [c for c in cols if c in df_final.columns]
    
    df_final = df_final[cols]

    df_final.to_csv(output_file, index=False)
  
if __name__ == "__main__":

    create_matrix_hdfs(
        structured_file='result/HDFS_v1/HDFS_2M.log_structured.csv',
        label_file='data/HDFS_v1/preprocessed/anomaly_label.csv', 
        output_file='result/HDFS_v1/HDFS_matrix.csv'
    )

    create_matrix_openstack(
        structured_file = 'result/OpenStack/openstack_structured.csv', 
        output_file = 'result/OpenStack/openstack_matrix.csv',
        window_size_min=5, 
        step_size_min=0.5
    )
    
  






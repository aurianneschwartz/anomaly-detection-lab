import os
from logparser.Drain import LogParser


# parsing of HDFS-v1 data with Drain parser

input_dir  = 'data/HDFS_v1/'  
output_dir = 'result/HDFS_v1/'
log_file   = 'HDFS_2M.log'
log_format = '<Date> <Time> <Pid> <Level> <Component>: <Content>'
regex      = [
    r'(blk_-?\d+)', # for capturing the block ids
    r'(/|)([0-9]+\.){3}[0-9]+(:[0-9]+|)(:|)', # for capturing IP addresses
    r'\d+' # for capturing numbers
]
st         = 0.45 # Similarity threshold    
depth      = 3 # Depth of all leaf nodes

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

parser = LogParser(log_format, indir=input_dir, outdir=output_dir, depth=depth, st=st, rex=regex)
parser.parse(log_file)




# parsing of OpenStack data with Drain parser

input_dir = 'data/OpenStack/'
output_dir = 'result/OpenStack/'
log_format = '<Logrecord> <Date> <Time> <Pid> <Level> <Component> <Content>'
regex = [
    r'((\d+\.){3}\d+,?)+', 
    r'/[^ ]+',             
    r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', 
    r'[0-9a-f]{32}',     
    r'\d+'                 
]
st         = 0.5 # Similarity threshold    
depth      = 4  # Depth of all leaf nodes

parser = LogParser(log_format, indir=input_dir, outdir=output_dir, depth=depth, st=st, rex=regex)

if not os.path.exists(output_dir):
    os.makedirs(output_dir)


parser.parse('openstack_normal1.log')
parser.parse('openstack_normal2.log')
parser.parse('openstack_abnormal.log')

import pandas as pd
import matplotlib.pyplot as plt

# FOR HDFS_v1
df_HDFS = pd.read_csv("result/HDFS_v1/HDFS_matrix.csv")  

#graph one : Distribution of normal vs anomalous blocks
class_counts = df_HDFS["Label"].value_counts().sort_index()

normal_count = class_counts.get(0, 0)
anomaly_count = class_counts.get(1, 0)
total = len(df_HDFS)

normal_rate = normal_count / total * 100
anomaly_rate = anomaly_count / total * 100

plt.figure()
plt.bar(["Normal", "Anomaly"],
        [normal_count, anomaly_count],
        color=["green", "red"])
plt.text(0, normal_count,
         f"{normal_count} ({normal_rate:.1f}%)",
         ha="center", va="bottom")
plt.text(1, anomaly_count,
         f"{anomaly_count} ({anomaly_rate:.1f}%)",
         ha="center", va="bottom")
plt.ylabel("Number of blocks")
plt.title("Distribution of normal vs anomalous blocks (for HDFS_v1)")
plt.tight_layout()
plt.savefig("result/HDFS_v1/label_distribution.png", dpi=300, bbox_inches="tight")



#graph two : Anomaly rate as a function of sequence length
# sequence length = total number of events in a block: seq_len = E1 + E2 + ... + En
event_cols = [c for c in df_HDFS.columns if c.startswith("E") and c != "Label"]
df_HDFS["seq_len"] = df_HDFS[event_cols].sum(axis=1)

max_len = df_HDFS["seq_len"].max()
bins = [0, 5, 10, 15, 20, 25, 50, max_len]
bin_labels = ["≤5", "6–10", "11–15", "16–20", "21–25", "26–50", ">50"]

df_HDFS["len_bin"] = pd.cut(df_HDFS["seq_len"], bins=bins, labels=bin_labels, right=True)

bin_mean = df_HDFS.groupby("len_bin", observed=True)["Label"].mean() * 100
plt.figure()
plt.bar(bin_mean.index.astype(str), bin_mean.values, color = "orange")

for i, v in enumerate(bin_mean.values):
    plt.text(i, v, f"{v:.1f}%", ha="center", va="bottom")

plt.ylabel("Anomaly rate (%)")
plt.xlabel("Sequence length (number of events)")
plt.title("Anomaly rate as a function of sequence length")
plt.tight_layout()
plt.savefig("result/HDFS_v1/anomaly_rate_sequence_length.png", dpi=300, bbox_inches="tight")



# FOR OPENSTACK

df_openstack = pd.read_csv("result/OpenStack/openstack_matrix.csv")
df_openstack_structured = pd.read_csv("result/OpenStack/openstack_structured.csv")

#graph one : Distribution of normal vs anomalous blocks
class_counts = df_openstack["Label"].value_counts().sort_index()

normal_count = class_counts.get(0, 0)
anomaly_count = class_counts.get(1, 0)
total = len(df_openstack)

normal_rate = normal_count / total * 100
anomaly_rate = anomaly_count / total * 100

plt.figure()
plt.bar(["Normal", "Anomaly"],
        [normal_count, anomaly_count],
        color=["green", "red"])
plt.text(0, normal_count,
         f"{normal_count} ({normal_rate:.1f}%)",
         ha="center", va="bottom")
plt.text(1, anomaly_count,
         f"{anomaly_count} ({anomaly_rate:.1f}%)",
         ha="center", va="bottom")
plt.ylabel("Number of blocks")
plt.title("Distribution of normal vs anomalous sequences (for OpenStack)")
plt.tight_layout()
plt.savefig("result/OpenStack/label_distribution.png", dpi=300, bbox_inches="tight")



#graph two : Anomaly rate for top-10 most frequent EventIds
event_count = df_openstack_structured.groupby("EventId")["Label"].count()

top_events = event_count.sort_values(ascending=False).head(10).index

event_mean = df_openstack_structured.groupby("EventId")["Label"].mean() * 100
event_mean_top = event_mean.loc[top_events]

plt.figure()
plt.bar(event_mean_top.index.astype(str), event_mean_top.values, color = "lightcoral")
plt.ylabel("Anomaly rate (%)")
plt.xlabel("EventId")
plt.title("Anomaly rate for top-10 most frequent EventIds (OpenStack)")
plt.tight_layout()
plt.savefig("result/OpenStack/anomaly_rate_by_eventid.png",
            dpi=300, bbox_inches="tight")



#graph three : Anomaly rate over time
df_openstack_structured["Datetime"] = pd.to_datetime(df_openstack_structured["Datetime"])
df_openstack_structured = df_openstack_structured.set_index("Datetime")
df_anomaly = df_openstack_structured[df_openstack_structured["Label"] == 1]

anomaly_counts = df_anomaly["Label"].resample("10min").count()
anomaly_counts = anomaly_counts[anomaly_counts > 0]

plt.figure(figsize=(10, 4))
plt.bar(anomaly_counts.index, anomaly_counts.values, width=0.006, color="salmon") 
plt.ylabel("Number of anomalies")
plt.xlabel("Time")
plt.title("Number of anomalies over time (per 10 minutes, OpenStack)")
plt.tight_layout()
plt.savefig("result/OpenStack/anomaly_count_over_time.png",
            dpi=300, bbox_inches="tight")


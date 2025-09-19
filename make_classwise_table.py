# make_classwise_table.py
import argparse, json, numpy as np
from sklearn.metrics import classification_report

parser = argparse.ArgumentParser()
parser.add_argument("--labels_npy", required=True)
parser.add_argument("--probs_npy", required=True)
parser.add_argument("--class_names", nargs="+", required=True)
parser.add_argument("--out_tex", required=True)
args = parser.parse_args()

y = np.load(args.labels_npy)
p = np.load(args.probs_npy).argmax(1)

rep = classification_report(y, p, target_names=args.class_names, output_dict=True)
with open(args.out_tex, "w") as f:
    f.write("\\begin{table}[htbp]\\centering\\small\\n")
    f.write("\\caption{Per-class F1 on the in-domain validation split (ensemble).}\\n")
    f.write("\\label{tab:classwise-f1}\\n")
    f.write("\\begin{tabular}{lcc}\\toprule\\n")
    f.write("Class & Precision & Recall \\\\ \\midrule\\n")
    for cname in args.class_names:
        pr = rep[cname]["precision"]; rc = rep[cname]["recall"]
        f.write(f"{cname} & {pr:.3f} & {rc:.3f} \\\\ \\n")
    f.write("\\bottomrule\\n\\end{tabular}\\n\\end{table}\\n")

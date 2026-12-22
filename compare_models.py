"""Run from the checkout with both result CSVs. No model weights required."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent / "results"
NAVY, TEAL, GRAY = "#162D49", "#007868", "#657B96"


def read(filename):
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if float(r["score_cutoff"]) == .5]
    data = {r["class"]: r for r in rows}
    if len(rows) != 21 or len(data) != 21 or "ALL" not in data:
        raise ValueError(f"Expected 20 classes and one total in {filename}")
    return data


def chart(labels, pairs, title, filename, height):
    fig, ax = plt.subplots(figsize=(11, height))
    fig.subplots_adjust(left=.17, right=.92, top=1-1.45/height, bottom=.85/height)
    fig.text(.055, 1-.31/height, "PASCAL VOC 2007    /    VALIDATION     •     2,510 IMAGES",
             size=10, color=TEAL, weight="bold")
    fig.text(.055, 1-.76/height, title, size=21, color=NAVY, weight="bold")
    for x, name, color in [(.055,"●  V1   Custom CNN",GRAY),(.34,"●  V2   SSD MobileNet V2",TEAL)]:
        fig.text(x,1-1.13/height,name,color=color,weight="bold",size=11)
    for i, (a,b) in enumerate(pairs):
        ax.plot([a,b],[i,i],lw=3,color="#CDDBE4",zorder=1)
        for value, color, direction in [(a,GRAY,-1),(b,TEAL,1)]:
            ax.scatter(value,i,s=75,color=color,zorder=3)
            ax.annotate(f"{value:.2%}",(value,i),xytext=(direction*9,0),
                        textcoords="offset points",ha="left" if direction>0 else "right",
                        va="center",color=color,weight="bold",size=10)
    ax.set(xticks=[0,.2,.4,.6,.8,1],xlim=(-.08,1.06),ylim=(len(labels)-.5,-.5))
    ax.set_yticks(range(len(labels)),labels)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(length=0,pad=8,labelcolor=NAVY,labelsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x",color="#E6EDF1")
    ax.set_axisbelow(True)
    fig.text(.055,.18/height,"Precision, recall and F1 use a 0.50 cutoff. AP uses all returned scores. V1 uses NMS 0.30 and V2 uses built-in NMS.",size=9,color=NAVY)
    fig.savefig(ROOT / filename,dpi=180,facecolor="white")
    plt.close(fig)


def main():
    a,b = read("validation_metrics.csv"),read("ssd_v2_metrics.csv")
    if a.keys()!=b.keys() or any(a[k]["objects"] != b[k]["objects"] for k in a):
        raise ValueError("Validation classes or support counts differ")
    def pair(k,field="AP50"):
        return tuple(float(d[k][field]) for d in (a,b))
    chart(["Precision","Recall","F1","mAP@0.50"],
          [pair("ALL",f) for f in ("precision","recall","F1","AP50")],
          "Detector performance across 20 classes","model_comparison.png",5)
    names = sorted(a.keys()-{"ALL"},key=lambda k:-pair(k)[1])
    pretty = {"diningtable":"Dining table","tvmonitor":"TV monitor","pottedplant":"Potted plant"}
    chart([pretty.get(k,k.capitalize()) for k in names],[pair(k) for k in names],
          "Average precision by class at IoU 0.50","class_ap50.png",11)
    for k in names:
        v1,v2 = pair(k)
        print(f"{k:14} {v1:.2%} -> {v2:.2%}   {(v2-v1)*100:+.2f} pp")


if __name__ == "__main__":
    main()

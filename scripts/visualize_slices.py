
import matplotlib.pyplot as plt
from graphchain.slicing import build_slices

def visualize(events):
    slices = build_slices(events, method="adaptive")
    counts = [len(s) for s in slices]
    plt.bar(range(len(counts)), counts)
    plt.xlabel("Slice index")
    plt.ylabel("# events per slice")
    plt.title("Adaptive Micro-Slice Distribution")
    plt.show()

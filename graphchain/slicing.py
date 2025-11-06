
import numpy as np

def build_slices(events, method="fixed", max_events=64, threshold=0.5):
    """
    Split a dynamic graph's event stream into micro-slices.
    events: list of (src, dst, timestamp)
    """
    slices = []
    current = []

    if method == "fixed":
        dt = np.median(np.diff([t for _, _, t in events]))
        start_t = events[0][2]
        for e in events:
            if e[2] - start_t > dt:
                slices.append(current)
                current = [e]
                start_t = e[2]
            else:
                current.append(e)

    elif method == "adaptive":
        last_t = events[0][2]
        for e in events:
            if len(current) >= max_events or abs(e[2] - last_t) > threshold:
                slices.append(current)
                current = [e]
            else:
                current.append(e)
            last_t = e[2]

    if current:
        slices.append(current)
    return slices

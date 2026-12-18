"""Grid targets use normalized center x, center y, width and height."""
import numpy as np

LABELS = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
GRID = 10
SIZE = 160


def encode(objects, width, height):
    target = np.zeros((GRID, GRID, 5 + len(LABELS)), np.float32)
    for label, x1, y1, x2, y2 in objects:
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Invalid box")
        x, y = (x1+x2)/(2*width), (y1+y2)/(2*height)
        w, h = (x2-x1)/width, (y2-y1)/height
        i, j = int(y*GRID), int(x*GRID)
        cell = target[i, j]
        # This baseline can represent only one center per cell.
        if cell[3]*cell[4] >= w*h:
            continue
        cell[:] = 0
        cell[:5] = [1, x*GRID-j, y*GRID-i, w, h]
        cell[5+LABELS.index(label)] = 1
    return target


def corners(i, j, cell):
    x, y, w, h = cell[1:5]
    x, y = (x+j)/GRID, (y+i)/GRID
    return np.clip([x-w/2, y-h/2, x+w/2, y+h/2], 0, 1)

import numpy as np
from jaxtyping import jaxtyped, Float32
from beartype import beartype
import matplotlib.pyplot as plt
from preprocess import PAD_POINTS, PAD_POINT, PAD_LETTERS, PAD_LETTER, NUM_CLASSES, MUX, MUY, STDX, STDY, one_hot_decode

@jaxtyped(typechecker=beartype)
def display_sequence(points : Float32[np.ndarray, f"{PAD_POINTS} 3"],
                     labels : Float32[np.ndarray, f"{PAD_LETTERS} {NUM_CLASSES}"] | None = None,
                     stroke_color : bool = True):
    """
    Displays a feature and label.

    Args:
        points: an array of points for a single feature (must be padded and normalized in the same format as used for training).
        labels: optional, an array of one-hot encoded points representing what is displayed.
        stroke_color: optional, True by default, writing is black, otherwise multicolored with a random color for each point to distinguish them
    """                                   

    points = points.copy()
    points[:, 0] = points[:, 0] * STDX + MUX
    points[:, 1] = points[:, 1] * STDY + MUY

    x, y = 0, 0
    fig, ax = plt.subplots()

    for i in range(PAD_POINTS):
        if tuple(points[i]) == PAD_POINT:
            break

        if i != 0:
            if points[i-1, 2] < 0.5:
                ax.plot([x, x + points[i, 0]], [y, y + points[i, 1]], color='k' if stroke_color else None)
            
            x += points[i, 0]
            y += points[i, 1]

    if labels is not None:
        fig.suptitle(one_hot_decode(labels))
    ax.set_yinverted(True)
    plt.show()

if __name__ == "__main__":
    from preprocess import load_features_labels
    tf, tl = load_features_labels("train")
    vf, vl = load_features_labels("test")
    display_sequence(tf[10122], tl[10122])
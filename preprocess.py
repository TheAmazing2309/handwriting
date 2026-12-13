import os
import re
import xml.etree.ElementTree as ET
import numpy as np
from typing import Literal
from jaxtyping import jaxtyped, Float32
from beartype import beartype

# Paths for trainset and testset split specifications
TRAINSET_PATHS = ["Dataset/testset_f.txt", "Dataset/testset_t.txt", "Dataset/trainset.txt"]
TESTSET_PATHS = ["Dataset/testset_v.txt"]

# Padding and typechecking constants
PAD_POINTS = 1940                           # Max number of points in any feature sequence
PAD_POINT = (999.0, 999.0, 999.0)
PAD_LETTERS = 71                            # Max number of letters in any label sequence
PAD_LETTER = 57
NUM_CLASSES = PAD_LETTER + 1                # Number of unique letters

@jaxtyped(typechecker=beartype)
def read_xml(path : str) -> Float32[np.ndarray, f"{PAD_POINTS} 3"]:
    """Return array of points read from the given xml file.

    Args:
        path: string with path to the xml file.

    Returns:
        Each point is a 3-long array, representing [dx, dy, penup].
        dx - change in pixels in the x direction from the previous point.
        dy - change in pixels in the y direction from the previous point.
        penup - 0 if the 'pen' was not lifted after drawing the point, 1 if it was.
        The array of points will be padded up to the length of PAD_POINTS with PAD_POINT
    """

    tree = ET.parse(path)
    root = tree.getroot()
    prevx, prevy = 0, 0
    points = []

    for item_num, item in enumerate(root.findall("StrokeSet")[0].findall("Stroke")):
        point_tags = item.findall("Point")
        for point_num, point in enumerate(point_tags):
            x = float(point.get("x"))
            y = float(point.get("y"))
            if item_num == 0 and point_num == 0:
                prevx, prevy = x, y
            points.append([x - prevx, y - prevy, 1 if point_num == len(point_tags) - 1 else 0])
            prevx, prevy = x, y

    if (len(points) < PAD_POINTS):
        points.extend([PAD_POINT for _ in range(PAD_POINTS - len(points))])

    return np.array(points, dtype=np.float32)

@jaxtyped(typechecker=beartype)
def read_features_labels(paths : list[str]) -> tuple[Float32[np.ndarray, f"lines {PAD_POINTS} 3"],
                                                     Float32[np.ndarray, f"lines {PAD_LETTERS} {NUM_CLASSES}"]]:
    """Return tuple of array of feature data and array of label data.

    Args:
        paths - list of strings with paths to files containing names of xml files that correspond to each split.
        In the Dataset with is in the different 'set' txt files.

    Returns:
        Feature data is an array with a padded sequence of points for each 'line' (feature).
        Label data is an array with a padded sequence of one-hot encoded letters that correspond to the feature at the
        same index in the feature data.
    """

    base_path = "Dataset/Strokes/lineStrokes/"
    letter_nums = {}

    lines = []
    labels = {}
    labels_list = []

    with open("Dataset/letters") as letters_f:
        for i, line in enumerate(letters_f):
            letter_nums[line.strip()] = i

    with open("Dataset/labels.mlf") as labels_f:
        current_key = None
        for line in labels_f:
            line = line.strip()
            if line.startswith("#!MLF!#"):
                continue
            if "/" in line:
                current_key = line.split("/")[-1].split(".")[0]
                labels[current_key] = []
            elif line != "." and line != "":
                labels[current_key].append(letter_nums[line])

    for label in labels.values():
        label.extend([PAD_LETTER] * (PAD_LETTERS - len(label)))

    for set_dir in paths:

        with open(set_dir) as set_f:
            for xml_dir in set_f:
                name = xml_dir.strip()
                if not name:
                    continue
                
                full_dir_path = f"{base_path}{name.split('-')[0]}/{re.sub(r'[a-z]$', '', name)}/"

                i = 1
                while True:
                    line_name = f"{name}-{i:02d}"
                    full_path = f"{full_dir_path}{line_name}.xml"
                    if not os.path.exists(full_path):
                        break
                    lines.append(read_xml(full_path))
                    labels_list.append(labels[line_name])
                    i += 1

    one_hot = np.eye(NUM_CLASSES, dtype=np.float32)
    return np.stack(lines), one_hot[np.array(labels_list)]

def save_features_labels():
    """Save output of read_features_labels if no save already exists."""

    if not os.path.exists("train_features.npy") or not os.path.exists("train_labels.npy"):
        train_features, train_labels = read_features_labels(TRAINSET_PATHS)
        np.save("train_features.npy", train_features)
        np.save("train_labels.npy", train_labels)
    if not os.path.exists("test_features.npy") or not os.path.exists("test_labels.npy"):
        test_features, test_labels = read_features_labels(TESTSET_PATHS)
        np.save("test_features.npy", test_features)
        np.save("test_labels.npy", test_labels)

@jaxtyped(typechecker=beartype)
def load_features_labels(t : Literal["train", "test"]) -> tuple[Float32[np.ndarray, f"lines {PAD_POINTS} 3"],
                                           Float32[np.ndarray, f"lines {PAD_LETTERS} {NUM_CLASSES}"]] | None:
    """Load train or test feature and label arrays from save.

    Args:
        t - either "train" or "test", corresponding to the arrays to be loaded
    
    Returns:
        tuple of arrays of feature and label data; if save not found, returns None instead.
    """

    if t.lower() == "train" and os.path.exists("train_features.npy") and os.path.exists("train_labels.npy"):
        return np.load("train_features.npy"), np.load("train_labels.npy")
    elif t.lower() == "test" and os.path.exists("test_features.npy") and os.path.exists("test_labels.npy"):
        return np.load("test_features.npy"), np.load("test_labels.npy")
    
    return None


if __name__ == "__main__":
    save_features_labels()

    tf, tl = load_features_labels("train")
    vf, fl = load_features_labels("test")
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
NUM_CLASSES = 57                            # Number of unique letters (padding is an all-zero vector, not a class)

# Interpolation & Data checking constants
SAMPLE_INTERVAL = 0.01                      # Seconds between tracker readings
GAP_FACTOR = 2.5                            # Cutoff for reading taking too long
TYPICAL_STEP = 18                           # Divide interpolation into chunks
ERROR_THRESHOLD = 300                       # Remove points that were made in normal time and longer than this

# Dataset constants
MUX  = 8.060356212154153
STDX = 41.539216517802345
MUY  = 0.1100259435832548
STDY = 36.633039565981534

@jaxtyped(typechecker=beartype)
def read_xml(path : str) -> Float32[np.ndarray, f"{PAD_POINTS} 3"]:
    """
    Return array of points read from the given xml file.

    Args:
        path: string with path to the xml file.

    Returns:
        Each point is a 3-long array, representing [dx, dy, penup].
        dx - change in pixels in the x direction from the previous point.
        dy - change in pixels in the y direction from the previous point.
        penup - 0 if the 'pen' was not lifted after drawing the point, 1 if it was.
        The array of points will be normalized padded up to the length of PAD_POINTS with PAD_POINT.
        Points that are flagged as being recording error (written too fast) are removed.
        Those that are recording misses (written fast and spread apart) are linearly interpolated to recreate missing data.
    """

    tree = ET.parse(path)
    root = tree.getroot()
    prevx, prevy, prevt = 0, 0, 0
    points = []

    for item_num, item in enumerate(root.findall("StrokeSet")[0].findall("Stroke")):
        point_tags = item.findall("Point")
        for point_num, point in enumerate(point_tags):
            x = float(point.get("x"))
            y = float(point.get("y"))
            t = float(point.get("time"))
            if item_num == 0 and point_num == 0:
                prevx, prevy = x, y

            is_last = point_num == len(point_tags) - 1
            dist = np.hypot(x - prevx, y - prevy)

            if point_num > 0 and t - prevt > GAP_FACTOR * SAMPLE_INTERVAL:
                n = max(1, min(round((t - prevt) / SAMPLE_INTERVAL), int(np.ceil(dist / TYPICAL_STEP))))      
                dx, dy = (x - prevx) / n, (y - prevy) / n
                for k in range(n):
                    points.append([dx, dy, 1 if (is_last and k == n - 1) else 0])
            elif point_num > 0 and dist >= ERROR_THRESHOLD:
                if is_last:
                    points[-1][2] = 1
                continue
            else:
                points.append([x - prevx, y - prevy, 1 if is_last else 0])

            prevx, prevy, prevt = x, y, t

    # mu_dx, sd_dx = np.mean([i[0] for i in points]), np.std([i[0] for i in points])
    # mu_dy, sd_dy = np.mean([i[1] for i in points]), np.std([i[1] for i in points])
    
    # for i in range(len(points)):
    #     points[i][0] = (points[i][0] - mu_dx) / sd_dx
    #     points[i][1] = (points[i][1] - mu_dy) / sd_dy

    points = [[(p[0] - MUX) / STDX, (p[1] - MUY) / STDY, p[2]] for p in points]

    if (len(points) < PAD_POINTS):
        points.extend([PAD_POINT for _ in range(PAD_POINTS - len(points))])

    return np.array(points, dtype=np.float32)

@jaxtyped(typechecker=beartype)
def read_features_labels(paths : list[str]) -> tuple[Float32[np.ndarray, f"lines {PAD_POINTS} 3"],
                                                     Float32[np.ndarray, f"lines {PAD_LETTERS} {NUM_CLASSES}"]]:
    """
    Return tuple of array of feature data and array of label data.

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

    for label in labels.values():
            label.extend([PAD_LETTER] * (PAD_LETTERS - len(label)))

    # rows 0-56 are the one-hot letters, row 57 (PAD_LETTER) is the all-zero padding vector
    one_hot = np.vstack([np.eye(NUM_CLASSES, dtype=np.float32), np.zeros((1, NUM_CLASSES), dtype=np.float32)])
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

def delete_features_labels():
    """Delete save files of features and labels."""

    if os.path.exists("train_features.npy"):
        os.remove("train_features.npy")
    if os.path.exists("test_features.npy"):
        os.remove("test_features.npy")
    if os.path.exists("train_labels.npy"):
        os.remove("train_labels.npy")
    if os.path.exists("test_labels.npy"):
        os.remove("test_labels.npy")

@jaxtyped(typechecker=beartype)
def load_features_labels(t : Literal["train", "test"]) -> tuple[Float32[np.ndarray, f"lines {PAD_POINTS} 3"],
                                           Float32[np.ndarray, f"lines {PAD_LETTERS} {NUM_CLASSES}"]] | None:
    """
    Load train or test feature and label arrays from save.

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

@jaxtyped(typechecker=beartype)
def one_hot_decode(letters : Float32[np.ndarray, f"{PAD_LETTERS} {NUM_CLASSES}"]) -> str:
    """
    Decodes a sequence of one-hot encoded letters into a string.

    Args:
        letters: a padded array of one-hot econded letters.
    
    Returns:
        A string with the human-readable letters corresponding to the array.
    """

    letter_conv = {}
    punct = {"sp" : " ", "pt" : ".", "km" : ",", "sc" : ";", "ga" : "-"}
    with open("Dataset/letters") as letters_f:
        for i, line in enumerate(letters_f):
            if len(line.strip()) < 2:
                letter_conv[i] = line.strip()
            else:
                letter_conv[i] = punct[line.strip()]

    out = ""
    decoded = np.argmax(letters, axis=-1)
    for i in range(PAD_LETTERS):
        if not letters[i].any():
            break
        out += letter_conv[decoded[i]]

    return out

if __name__ == "__main__":
    delete_features_labels()
    print("Deleted saved arrays")
    save_features_labels()
    print("Saved arrays")

    # tf, tl = load_features_labels("train")
    # vf, fl = load_features_labels("test")

    # tf, tl = read_features_labels(TRAINSET_PATHS)
    # vf, fl = read_features_labels(TESTSET_PATHS)

    # arr_x = []
    # arr_y = []

    # for line in tf:
    #     for point in line:
    #         if point[2] == PAD_POINT[2]:
    #             break
    #         arr_x.append(point[0])
    #         arr_y.append(point[1])

    # print(f"mux {np.mean(np.array(arr_x, dtype=np.float32))} stdx {np.std(np.array(arr_x, dtype=np.float32))}")
    # print(f"muy {np.mean(np.array(arr_y, dtype=np.float32))} stdy {np.std(np.array(arr_y, dtype=np.float32))}")

    #read_features_labels(TRAINSET_PATHS)
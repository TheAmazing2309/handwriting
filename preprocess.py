import xml.etree.ElementTree as ET
import jax
import jax.numpy as jnp
from jaxtyping import jaxtyped, Float32, Array
from beartype import beartype

jax.config.update("jax_platforms", "cpu")

TRAINSET_PATHS = ["Dataset/testset_f.txt", "Dataset/testset_t.txt", "Dataset/trainset.txt"]
TESTSET_PATHS = ["Dataset/testset_v.txt"]
PAD_POINTS = 1342
PAD_POINT = (999.0, 999.0, 999.0)

@jaxtyped(typechecker=beartype)
def read_xml(path : str) -> Float32[Array, f"{PAD_POINTS} 3"]:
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
        points.extend([PAD_POINT for i in range(PAD_POINTS - len(points))])

    return jnp.array(points, dtype=jnp.float32)

@jaxtyped(typechecker=beartype)
def read_xml_dir(paths : list[str]) -> Float32[Array, f"lines {PAD_POINTS} 3"]:
    base_path = "Dataset/Strokes/lineStrokes/"
    lines = []

    for set_dir in paths:
        with open(set_dir) as set_f:
            for xml_dir in set_f:
                xml_dir_split = xml_dir.strip().split("-")
                full_dir_path = base_path + xml_dir_split[0] + "/" + xml_dir.strip() + "/"

                i = 1
                while True:
                    try:
                        full_path = full_dir_path + xml_dir.strip() + "-" + ("0" if i < 10 else "") + str(i) + ".xml"
                        print(full_path)
                        lines.append(read_xml(full_path))
                    except Exception as e:
                        print(f"{e}\n{full_path}")
                        break
                    i+=1

    return jnp.stack(lines)

if __name__ == "__main__":
    i = 0
    # with open("Dataset/testset_f.txt") as f:
    #     print("f")
    #     for line in f:
    #         i+=1
    # print(i)
    # i = 0
    # with open("Dataset/testset_t.txt") as f:
    #     print("t")
    #     for line in f:
    #         i+=1
    # print(i)
    # i = 0
    # with open("Dataset/testset_v.txt") as f: # TO BE USED FOR TESTING/VALIDATION
    #     print("v")
    #     for line in f:
    #         i+=1
    # print(i)
    # i = 0
    # with open("Dataset/trainset.txt") as f:
    #     print("train")
    #     for line in f:
    #         i+=1
    # print(i)
    
    print(read_xml_dir(TRAINSET_PATHS))
    print(read_xml_dir(TESTSET_PATHS))
    #print(f"FDFDFFDD {mp_test}")
    #print(read_xml("Dataset/Strokes/lineStrokes/a02/a02-000/a02-000-00.xml"))
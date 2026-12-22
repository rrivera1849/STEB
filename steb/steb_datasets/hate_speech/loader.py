import os

import pandas as pd


def load_hate_speech_dataset(path: str):
    """
        GitHub: https://github.com/Vicomtech/hate-speech-dataset
        Paper: https://aclanthology.org/W18-51.pdf
    """
    records = []

    annotations = pd.read_csv(os.path.join(path, "annotations_metadata.csv"))
    test_dir = os.path.join(path, "sampled_test")
    # TODO: sort this listing. Only 200 of the 239 texts of each class are kept, in listing
    # order, so the evaluated texts differ between file systems. Sorting changes the scores,
    # so it needs a new board version; until then the data of these runs is not verified.
    for fname in os.listdir(test_dir):
        if fname.startswith("."):
            continue  # hidden files such as .DS_Store
        with open(os.path.join(test_dir, fname), "r") as f:
            text = f.read()
        file_id = os.path.splitext(fname)[0]
        label = annotations[annotations["file_id"] == file_id]["label"].iloc[0]

        records.append({
            "text": text,
            "label": label,
        })

    return records

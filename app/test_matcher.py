from pathlib import Path

from matcher import FaceMatcher


folder = Path(__file__).parent

matcher = FaceMatcher()

reference = matcher.get_embedding(folder / "person.jpg")
target = matcher.get_embedding(folder / "person2.png")

if reference is None:
    print("No face found in reference image.")
elif target is None:
    print("No face found in target image.")
else:
    similarity, is_match = matcher.compare(reference, target)

    print("Similarity:", similarity)

    if is_match:
        print("POSSIBLE MATCH")
    else:
        print("NO MATCH")
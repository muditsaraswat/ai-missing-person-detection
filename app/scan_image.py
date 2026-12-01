
import cv2
from pathlib import Path

from matcher import FaceMatcher
from database import find_matches


def scan_image(image_path):

    matcher = FaceMatcher()

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Could not read image.")

    faces = matcher.app.get(image)

    results = []

    for index, face in enumerate(faces):

        embedding = face.embedding

        # Retrieve ranked candidate identities
        candidates = find_matches(
            embedding,
            threshold=0.40,
            top_k=3
        )

        # Extract the strongest candidate
        if candidates:
            primary = candidates[0]
            name = primary["name"]
            similarity = primary["similarity"]
        else:
            name = None
            similarity = -1

        # Get face coordinates
        x1, y1, x2, y2 = face.bbox.astype(int)

        # Keep coordinates inside image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        # Crop the detected face
        face_crop = image[y1:y2, x1:x2]

        # OpenCV uses BGR, Streamlit expects RGB
        face_crop = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2RGB
        )

        result = {
            "face_number": index + 1,
            "name": name,
            "similarity": similarity,
            "candidates": candidates,
            "face_crop": face_crop,
            "bbox": (x1, y1, x2, y2)
        }

        results.append(result)

    return results


# Test the function directly
if __name__ == "__main__":

    folder = Path(__file__).parent

    image_path = folder / "person.jpg"

    results = scan_image(image_path)

    print(f"Faces detected: {len(results)}")

    for result in results:

        print()
        print(f"Face {result['face_number']}")

        if result["candidates"]:

            print("POSSIBLE MATCH")

            for rank, candidate in enumerate(
                result["candidates"], start=1
            ):
                print(f"Rank {rank}: {candidate['name']}")
                print("Similarity:", candidate["similarity"])

        else:

            print("NO MATCH")

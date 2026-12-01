import cv2
import numpy as np
from pathlib import Path
from insightface.app import FaceAnalysis

# Create the face analysis model
app = FaceAnalysis()

# Use CPU
app.prepare(ctx_id=-1)

def get_face_embedding(image_path):
    image = cv2.imread(str(image_path))
    
    if image is None:
        print(f"Could not read image: {image_path}")
        return None
    
    faces = app.get(image)
    
    if len(faces) == 0:
        print(f"No face found in {image_path}")
        return None
    
    return faces[0].embedding


# Get the two embeddings

folder = Path(__file__).parent

embedding1 = get_face_embedding(folder / "person.jpg")
embedding2 = get_face_embedding(folder / "person3.jpg")

# Caclulate cosine similarity

if embedding1 is not None and embedding2 is not None:
    
    similarity = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1)* np.linalg.norm(embedding2))
    
    print("Cosine similarity:", similarity)
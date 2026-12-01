import cv2
import numpy as np
from insightface.app import FaceAnalysis


MATCH_THRESHOLD = 0.49

class FaceMatcher:
    
    def __init__(self):
        self.app = FaceAnalysis()
        self.app.prepare(ctx_id = 1)
        
    def get_embedding(self, image_path):
        
        image = cv2.imread(str(image_path))
        
        
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        faces = self.app.get(image)
        
        if len(faces) == 0:
            return None
        
        #
        
        face = max(
            faces,
            key = lambda face: (face.bbox[2] - face.bbox[0])
            * (face.bbox[3] - face.bbox[1])
        )
        
        return face.embedding
    
    def compare(self, reference_embedding, target_embedding):
        
        similarity = np.dot(
            reference_embedding,
            target_embedding
        ) / (
            np.linalg.norm(reference_embedding)
            * np.linalg.norm(target_embedding)
        ) 
        
        is_match = similarity >= MATCH_THRESHOLD
        
        return similarity, is_match  
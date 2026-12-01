from pathlib import Path

from matcher import FaceMatcher

from database import find_match

folder = Path(__file__).parent

matcher = FaceMatcher()

target_image = folder / "person3.jpg"

target_embedding = matcher.get_embedding(target_image)

if target_embedding is None:
    
    print("No face found in target image.")
    
else:
    
    name, similarity = find_match(target_embedding)
    
    print("Similarity:", similarity)
    
    if name:
        print("POSSIBLE MATCH FOUND")
        print("Person:", name)
        
    else:
        print("NO MATCH FOUND")    
        
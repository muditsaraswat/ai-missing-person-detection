from pathlib import Path
from matcher import FaceMatcher
from database import register_person

folder = Path(__file__).parent
matcher = FaceMatcher()

image_path = folder / "person.jpg"

embedding = matcher.get_embedding(image_path)

if embedding is None:
    print("No face found. Person was not registered.")
    
else:
    register_person("Mudit", embedding)    
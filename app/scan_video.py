import cv2
from pathlib import Path

from matcher import FaceMatcher
from database import find_match


def scan_video(video_path, progress_callback=None):

    matcher = FaceMatcher()
    
    print("Starting video scan...")

    results_folder = Path(__file__).parent / "results"
    results_folder.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        fps = 30
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_number = 0
    frame_skip = 15

    matched_people = set()

    results = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        # Process every 10th frame
        if frame_number % frame_skip != 0:
            continue

        current_time = frame_number / fps
        
        print(
            f"\rProcessing: {current_time:.1f} seconds",
            end="",
            flush = True
        )
        
        if progress_callback and total_frames > 0:
            
            progress = frame_number / total_frames
            
            progress_callback(
                progress,
                current_time
            )

        faces = matcher.app.get(frame)

        for face in faces:

            embedding = face.embedding

            name, similarity = find_match(embedding)

            if name is None:
                continue

            # Report each person only once per video
            if name in matched_people:
                continue

            matched_people.add(name)

            minutes = int(current_time // 60)
            seconds = int(current_time % 60)

            timestamp = f"{minutes:02d}-{seconds:02d}"

            output_file = results_folder / f"{name}_{timestamp}.jpg"

            cv2.imwrite(str(output_file), frame)

            result = {
                "name": name,
                "similarity": float(similarity),
                "timestamp": f"{minutes:02d}:{seconds:02d}",
                "evidence_frame": str(output_file)
            }

            results.append(result)

    cap.release()
    print()
    print("VIDEO PROCESSING FINISHED")

    return results


# Test the function directly
if __name__ == "__main__":

    folder = Path(__file__).parent

    video_path = folder / "testvid2.mov"

    results = scan_video(video_path)

    print()
    print("VIDEO SCAN COMPLETE")

    if not results:

        print("No possible matches found.")

    else:

        for result in results:

            print()
            print("POSSIBLE MATCH")
            print("Person:", result["name"])
            print("Similarity:", result["similarity"])
            print("Timestamp:", result["timestamp"])
            print("Evidence frame:", result["evidence_frame"])
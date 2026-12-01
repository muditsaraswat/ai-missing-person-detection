import streamlit as st
import cv2
import tempfile
from pathlib import Path

from matcher import FaceMatcher
from database import register_person, load_people
from scan_image import scan_image
from scan_video import scan_video


st.set_page_config(
    page_title="Missing Person Detection",
    page_icon="🔎",
    layout="wide"
)


st.title("AI-assisted facial matching for images and video evidence")

st.divider()

st.write(
    "AI-powered system for detecting possible missing-person matches "
    "in images and videos."
)


st.divider()


#Sidebar Nav

with st.sidebar:

    st.markdown(
        """
        <div style="
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 2px;
        ">
            <span style="font-size: 24px;">🔎</span>
            <span style="
                font-size: 23px;
                font-weight: 700;
                color: white;
            ">
                Missing Person
            </span>
        </div>

        <div style="
            font-size: 11px;
            color: #9ca3af;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-left: 33px;
        ">
            Detection System
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()
    
    st.markdown(
    "<div style='font-weight:700; font-size:16px;'>Operations</div>",
    unsafe_allow_html=True
)
    # ...

    
    st.divider()
    
    
    option = st.radio(
        "Select an operation",
        [
            "👤 Register Person",
            "📷 Scan Image",
            "📹 Scan Video"
        ],
        label_visibility = "collapsed"
    )
    
    st.divider()
    
    st.markdown(
    "<div style='font-weight:700; font-size:16px;'>System</div>",
    unsafe_allow_html=True
)
    
    people = load_people()
    
    st.write(
        f"👥 Registered People: **{len(people)}**"
    )
    
    st.write("🟢 Engine Ready")
    st.caption("InsightFace • CPU")

#Registeration

if option == "👤 Register Person":

    st.subheader("👤 Register Missing Person")

    name = st.text_input("Person Name")

    image = st.file_uploader(
        "Upload Reference Photo",
        type=["jpg", "jpeg", "png"]
    )

    if image is not None:
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
         st.image(
            image,
            caption="Reference Photo",
            width=300
        )

    if st.button("Register Person"):

        if not name:
            st.error("Please enter the person's name.")

        elif image is None:
            st.error("Please upload a reference photo.")

        else:

            try:

                # Save uploaded image temporarily
                suffix = Path(image.name).suffix

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(image.getvalue())
                    temp_path = Path(temp_file.name)

                # Generate face embedding
                matcher = FaceMatcher()

                embedding = matcher.get_embedding(temp_path)

                # Remove temporary file
                temp_path.unlink()

                if embedding is None:

                    st.error(
                        "No face detected. "
                        "Please upload a clear photo containing a face."
                    )

                else:

                    register_person(name, embedding)

                    st.success(
                        f"✅ {name} registered successfully!"
                    )

            except Exception as e:

                st.error(f"Something went wrong: {e}")



# Scan an Image

elif option == "📷 Scan Image":

    st.subheader("📷 Image Analysis")

    image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if image is not None:

        # Save uploaded image temporarily
        suffix = Path(image.name).suffix

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(image.getvalue())
            temp_path = Path(temp_file.name)

        # Preview original image
        st.image(
            image,
            caption="Original Image",
            width=250
        )

        if st.button("🔍 Scan Image"):

            try:

                # Run face recognition
                results = scan_image(temp_path)

                # Load image with OpenCV
                annotated_image = cv2.imread(
                    str(temp_path)
                )

                # Count results
                total_faces = len(results)

                possible_matches = sum(
                    1
                    for result in results
                    if result["name"]
                )

                no_matches = (
                    total_faces - possible_matches
                )

                # Draw face boxes
                for result in results:

                    x1, y1, x2, y2 = result["bbox"]

                    if result["name"]:

                        # Orange box for possible match
                        box_color = (0, 165, 255)

                        label = (
                            f"Face {result['face_number']}: "
                            f"{result['name']}"
                        )

                    else:

                        # Gray box for no match
                        box_color = (180, 180, 180)

                        label = (
                            f"Face {result['face_number']}"
                        )

                    cv2.rectangle(
                        annotated_image,
                        (x1, y1),
                        (x2, y2),
                        box_color,
                        3
                    )

                    cv2.putText(
                        annotated_image,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        box_color,
                        2
                    )

                # Convert BGR → RGB
                annotated_image = cv2.cvtColor(
                    annotated_image,
                    cv2.COLOR_BGR2RGB
                )

                st.divider()

                st.subheader("📊 Scan Summary")

                # Summary
                col1, col2, col3 = st.columns(3)

                with col1:

                    st.write("### 👥")
                    st.write(
                        f"**{total_faces}**"
                    )
                    st.caption(
                        "Faces Detected"
                    )

                with col2:

                    st.write("### ⚠️")
                    st.write(
                        f"**{possible_matches}**"
                    )
                    st.caption(
                        "Possible Matches"
                    )

                with col3:

                    st.write("### ❌")
                    st.write(
                        f"**{no_matches}**"
                    )
                    st.caption(
                        "No Match"
                    )

                st.divider()

                # Annotated image
                st.subheader(
                    "🧠 Detection Map"
                )

                st.image(
                    annotated_image,
                    caption=(
                        "Detected faces and "
                        "matching results"
                    ),
                    width=250
                )
                
                
                
                
                #possible matches
                
                matches = [ 
                           result
                           for result in results
                           if result["candidates"]
                           ]
                
                if matches:
                    
                    st.divider()
                    st.subheader("⚠️ Possible Matches")
                    
                    for result in matches:
                        
                        col1, col2=  st.columns([1, 3])
                        
                        with col1:
                            
                            st.image(
                                result["face_crop"],
                                caption=f"Face {result['face_number']}",
                                width=100
                            )
                        
                        with col2:
                            
                            candidates = result["candidates"]
                            
                            #Primary candidate
                            
                            primary = candidates[0]
                            
                            st.info(
                                f"⚠️ PRIMARY POSSIBLE MATCH: "
                                f"{primary['name']}"
                            )
                            
                            st.write(
                                f"**Cosine Similarity:** "
                                f"{primary['similarity']:.3f}"
                            )
                            
                            st.write(
                                f"**Cosine Similarity:**"
                                f"{primary['similarity']:.3f}"
                            )
                            
                            st.write(
                                f"**Detected as:** Face "
                                f"{result['face_number']}"
                            )
                            
                            #Alternative candidates
                            
                            alternatives = candidates[1:]
                            
                            if alternatives:
                                
                                with st.expander(
                                    f"View {len(alternatives)} alternative candidate(s)"
                                ):
                                    
                                    for rank, candidate in enumerate(
                                        alternatives,
                                        start = 2
                                    ):
                                        
                                        st.write(
                                            f"**Rank {rank}:"
                                            f"{candidate['name']}**"
                                        )
                                        
                                        st.write(
                                            f"Cosine Similarity: "
                                            f"{candidate['similarity']:.3f}"
                                        )
                                        
                                        st.divider()
                
                else:
                    
                    st.info("No possible matches found.")
                        

                # Other detected faces
                other_faces = [
                    result
                    for result in results
                    if not result["candidates"]
                ]

                if other_faces:

                    st.divider()

                    with st.expander(
                        f"Other {len(other_faces)} "
                        f"Detected Faces"
                    ):

                        for result in other_faces:

                            col1, col2 = st.columns(
                                [1, 3]
                            )

                            with col1:

                                st.image(
                                    result["face_crop"],
                                    caption=(
                                        f"Face "
                                        f"{result['face_number']}"
                                    ),
                                    width=100
                                )

                            with col2:

                                st.write(
                                    f"**Face "
                                    f"{result['face_number']}**"
                                )

                                st.write(
                                    "❌ No Match"
                                )

                                st.write(
                                    f"Best similarity: "
                                    f"**"
                                    f"{result['similarity']:.3f}"
                                    f"**"
                                )

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )

            finally:

                # Remove temporary image
                if temp_path.exists():

                    temp_path.unlink()



# Video scanning 


elif option == "📹 Scan Video":
    
    st.subheader("📹 Scan Video")
    
    video = st.file_uploader(
        "Upload CCTV / Video",
        type=["mp4", "avi", "mov"]
    )
    
    if video is not None:
        
        st.video(video)
        
        if st.button("🔍 Scan Video"):
            
            try:
                
                # Save uploaded video temporarily
                suffix = Path(video.name).suffix

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:
                    
                    temp_file.write(video.getvalue())
                    temp_path = Path(temp_file.name)
                    
                progress_bar = st.progress(
                    0,
                    text = "🎥 Starting video scan..."
                )
                
                def update_progress(progress,current_time):
                    
                    progress_bar.progress(
                        progress,
                        text =(
                             f"🎥 Processing video..."
                             f"{progress:.0%}"
                             f"• Timestamp: {current_time:.1f}s"
                        )
                    )
                
                #Run the video scanner
                
                results = scan_video(
                    temp_path,
                    progress_callback = update_progress
                )
                
                progress_bar.empty()
                
                #Remove temporary video file
                temp_path.unlink()
                
                st.divider()
                
                st.subheader("📊 Video Scan Results")
                
                st.info("✅ Scan Complete")
                
                possible_sightings = len(results)
                
                col1, col2, col3 = st.columns([1, 1, 1])
                
                with col1:
                    st.write("### 👁️")
                    st.write(f"**{possible_sightings}**")
                    st.caption("Possible Sightings")
                    
                with col2:
                    st.write("### 🎥")
                    st.write("**Analyzed**")
                    st.caption("Video Scan")
                    
                with col3:
                    if possible_sightings > 0:
                        st.write("### ⚠️")
                        st.write("**Match Found**")
                        st.caption("Review Evidence")
                    else:
                        st.write("### ✅")
                        st.write("**Clear**")
                        st.caption("No Possible Match")
                st.divider()
                
                if not results:
                    
                    st.info(
                        "No possible matches were found in the video"
                    )
                    
                else:
                    
                    st.write(
                        f"**{len(results)} possible sighting(s) detected.**"
                    )
                    
                    for result in results:
                        
                        st.info(
                            f"⚠️ POSSIBLE MATCH:"
                            f"{result['name']}"
                        )
                        
                        col1, col2 = st.columns([1, 1.5])
                        
                        with col1:
                            
                            st.image(
                                result["evidence_frame"],
                                caption="Evidence frame",
                                width = 400
                            )
                        with col2:
                            
                            st.write(
                                f"### 👤 {result['name']}"
                            )
                            
                            st.write(
                                "**Detection Details**"
                            )
                            
                            st.write(
                                f"**Cosine Similarity:** "
                                f"{result['similarity']:.3f}"
                            )
                            
                            st.write(
                                f"**Timestamp:** "
                                f"{result['timestamp']}"
                            )
                            
                            st.write(
                                "**Status:** ⚠️ Possible Match"
                            )
                            
                        st.divider()
                        
            except Exception as e:
                
                st.error(
                    f"Something went wrong: {e}"
                )
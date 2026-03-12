import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np 


st.title("Smart Waste Detection using YOLOv8")

model = YOLO("best.pt")

uploaded_file = st.file_uploader("Upload Trash Image",type=["jpg","png","jpeg"])

if uploaded_file is not None:

    # Show uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Convert image to numpy
    img_array = np.array(image)

    # Run prediction
    results = model.predict(img_array)

    # Show detection image
    result_img = results[0].plot()
    st.image(result_img, caption="Detection Result", use_column_width=True)

    # Show detected classes
    st.subheader("Detected Objects")

    boxes = results[0].boxes

    if boxes is not None:
        for box in boxes:
            class_id = int(box.cls)
            conf = float(box.conf)
            class_name = model.names[class_id]

            st.write(f"{class_name} : {conf:.2f}")
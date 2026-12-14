import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Digital Image Processing Simulator", layout="wide")
st.title("Digital Image Processing Simulator")

# ---------- Step 1: Upload image ----------
file = st.file_uploader("Step 1: Upload an image", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Please upload a JPG or PNG image.")
    st.stop()

rgb = np.array(Image.open(file).convert("RGB"))
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
height, width = gray.shape
total_pixels = width * height
st.success("Image loaded")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Image Viewer", "Bits & Bytes", "Sampling", "Quantization"]
)

# ---------- Module 1: Digital Image Viewer ----------
with tab1:
    st.header("Digital Image Viewer")
    col1, col2 = st.columns(2)
    col1.image(rgb, caption="Original RGB image")
    col2.image(gray, caption="Grayscale image")

    st.write(f"**Image dimensions:** {width} x {height}")
    st.write(f"**RGB shape:** {rgb.shape}")
    st.write(f"**Grayscale shape:** {gray.shape}")

    st.subheader("Grayscale pixel values (top-left 10 x 10)")
    st.dataframe(gray[:10, :10])

# ---------- Module 2: Bits and Bytes Analyzer ----------
with tab2:
    st.header("Bits and Bytes Analyzer")
    st.write(f"**Width:** {width} pixels")
    st.write(f"**Height:** {height} pixels")
    st.write(f"**Total pixels:** {total_pixels}")

    st.subheader("Memory analysis (uncompressed)")
    rgb_bytes = total_pixels * 24 / 8
    gray_bytes = total_pixels * 8 / 8
    st.table([
        {"Image": "RGB", "Bits per pixel": 24,
         "Bytes": f"{rgb_bytes:.0f}", "KB": f"{rgb_bytes / 1024:.2f}"},
        {"Image": "Grayscale", "Bits per pixel": 8,
         "Bytes": f"{gray_bytes:.0f}", "KB": f"{gray_bytes / 1024:.2f}"},
    ])

    st.subheader("Individual pixel value")
    x = st.number_input("x (column)", 0, width - 1, 0)
    y = st.number_input("y (row)", 0, height - 1, 0)
    st.write(f"**RGB value:** {rgb[y, x].tolist()}")
    st.write(f"**Grayscale value:** {gray[y, x]}")

# ---------- Module 3: Image Sampling ----------
with tab3:
    st.header("Image Sampling")
    factor = st.selectbox("Select sampling factor", [2, 4, 8])

    sampled = rgb[::factor, ::factor]
    new_height, new_width = sampled.shape[:2]
    enlarged = cv2.resize(sampled, (width, height),
                          interpolation=cv2.INTER_NEAREST)

    col1, col2 = st.columns(2)
    col1.image(rgb, caption="Original image")
    col2.image(enlarged, caption="Sampled image (enlarged to compare)")

    st.subheader("Comparison")
    st.table([
        {"Image": "Original", "Width": width, "Height": height,
         "Total pixels": total_pixels},
        {"Image": "Sampled", "Width": new_width, "Height": new_height,
         "Total pixels": new_width * new_height},
    ])

# ---------- Module 4: Image Quantization ----------
with tab4:
    st.header("Image Quantization")
    levels = st.selectbox("Select intensity levels", [2, 4, 8, 16])

    step = 256 // levels
    quantized = ((gray // step) * (255 // (levels - 1))).astype(np.uint8)

    col1, col2 = st.columns(2)
    col1.image(gray, caption="Grayscale (256 levels)")
    col2.image(quantized, caption=f"Quantized ({levels} levels)")

    st.subheader("Intensity-level reduction analysis")
    bits = int(np.log2(levels))
    st.table([
        {"Image": "Original", "Levels": 256, "Bits per pixel": 8,
         "KB": f"{total_pixels * 8 / 8 / 1024:.2f}"},
        {"Image": "Quantized", "Levels": levels, "Bits per pixel": bits,
         "KB": f"{total_pixels * bits / 8 / 1024:.2f}"},
    ])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].hist(gray.ravel(), bins=256, range=(0, 256))
    axes[0].set_title("Original histogram")
    axes[1].hist(quantized.ravel(), bins=256, range=(0, 256))
    axes[1].set_title("Quantized histogram")
    st.pyplot(fig)
    plt.close(fig)

    st.write("Fewer levels need fewer bits, but smooth areas turn into "
             "visible bands (false contouring).")
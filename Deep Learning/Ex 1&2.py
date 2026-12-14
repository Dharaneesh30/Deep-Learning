import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Digital Image Processing Simulator", layout="wide")
st.title("Digital Image Processing Simulator")

uploaded_file = st.file_uploader(
    "Step 1: Upload an image", type=["jpg", "jpeg", "png"]
)
if uploaded_file is None:
    st.info("Please upload a JPG or PNG image.")
    st.stop()

rgb = np.array(Image.open(uploaded_file).convert("RGB"))
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
height, width = gray.shape
total_pixels = width * height
st.success("Image loaded")

viewer_tab, bits_tab, sampling_tab, quantization_tab = st.tabs(
    ["Image Viewer", "Bits & Bytes", "Sampling", "Quantization"]
)

with viewer_tab:
    st.header("Digital Image Viewer")
    original_column, grayscale_column = st.columns(2)
    original_column.image(rgb, caption="Original RGB image")
    grayscale_column.image(gray, caption="Grayscale image")

    st.write(f"**Image dimensions:** {width} × {height} pixels")
    st.write(f"**RGB shape:** {rgb.shape}")
    st.write(f"**Grayscale shape:** {gray.shape}")

    st.subheader("Top-left RGB pixel values (up to 10 × 10)")
    rgb_pixels = np.array(
        [
            [f"({red}, {green}, {blue})" for red, green, blue in row]
            for row in rgb[:10, :10]
        ]
    )
    st.dataframe(rgb_pixels)
    st.subheader("Top-left grayscale pixel values (up to 10 × 10)")
    st.dataframe(gray[:10, :10])

with bits_tab:
    st.header("Bits and Bytes Analyzer")
    st.write(f"**Width:** {width} pixels")
    st.write(f"**Height:** {height} pixels")
    st.write(f"**Total pixels:** {total_pixels}")

    rgb_bytes = total_pixels * 3
    grayscale_bytes = total_pixels
    st.subheader("Uncompressed image memory")
    st.table(
        [
            {
                "Image": "RGB",
                "Bits per pixel": 24,
                "Bytes": rgb_bytes,
                "KB": f"{rgb_bytes / 1024:.2f}",
            },
            {
                "Image": "Grayscale",
                "Bits per pixel": 8,
                "Bytes": grayscale_bytes,
                "KB": f"{grayscale_bytes / 1024:.2f}",
            },
        ]
    )

    st.subheader("Individual pixel value")
    x = st.number_input("x (column)", min_value=0, max_value=width - 1, value=0)
    y = st.number_input("y (row)", min_value=0, max_value=height - 1, value=0)
    st.write(f"**RGB value at ({x}, {y}):** {rgb[y, x].tolist()}")
    st.write(f"**Grayscale value at ({x}, {y}):** {int(gray[y, x])}")

with sampling_tab:
    st.header("Image Sampling")
    factor = st.selectbox("Select sampling factor", [2, 4, 8])

    sampled = rgb[::factor, ::factor]
    sampled_height, sampled_width = sampled.shape[:2]
    enlarged = cv2.resize(
        sampled, (width, height), interpolation=cv2.INTER_NEAREST
    )

    original_column, sampled_column = st.columns(2)
    original_column.image(rgb, caption="Original image")
    sampled_column.image(
        sampled,
        caption=(
            f"Sampled image ({sampled_width} × {sampled_height} pixels; "
            f"displayed enlarged for comparison)"
        ),
    )
    st.image(
        enlarged,
        caption="Nearest-neighbor enlargement showing the sampled pixels",
    )

    st.subheader("Resolution comparison")
    st.table(
        [
            {
                "Image": "Original",
                "Width": width,
                "Height": height,
                "Total pixels": total_pixels,
            },
            {
                "Image": "Sampled",
                "Width": sampled_width,
                "Height": sampled_height,
                "Total pixels": sampled_width * sampled_height,
            },
        ]
    )

with quantization_tab:
    st.header("Image Quantization")
    levels = st.selectbox("Select intensity levels", [2, 4, 8, 16])

    level_indices = np.rint(gray.astype(np.float32) * (levels - 1) / 255)
    quantized = np.rint(level_indices * 255 / (levels - 1)).astype(np.uint8)

    original_column, quantized_column = st.columns(2)
    original_column.image(gray, caption="Grayscale (256 levels)")
    quantized_column.image(
        quantized, caption=f"Quantized grayscale ({levels} levels)"
    )

    st.subheader("Intensity-level reduction analysis")
    bits_per_pixel = int(np.log2(levels))
    st.table(
        [
            {
                "Image": "Original grayscale",
                "Intensity levels": 256,
                "Bits per pixel": 8,
                "Memory (KB)": f"{total_pixels / 1024:.2f}",
            },
            {
                "Image": "Quantized grayscale",
                "Intensity levels": levels,
                "Bits per pixel": bits_per_pixel,
                "Memory (KB)": (
                    f"{total_pixels * bits_per_pixel / 8 / 1024:.2f}"
                ),
            },
        ]
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].hist(gray.ravel(), bins=256, range=(0, 256))
    axes[0].set_title("Original histogram")
    axes[1].hist(quantized.ravel(), bins=256, range=(0, 256))
    axes[1].set_title("Quantized histogram")
    st.pyplot(figure)
    plt.close(figure)

    st.write(
        "Using fewer intensity levels reduces the theoretical bits per pixel, "
        "but can create visible bands (false contouring)."
    )

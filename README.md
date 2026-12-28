# Cat vs. Dog Studio — OpenCV Darkroom & CNN Classification Lab

A Python-based **Cat vs. Dog image classification** project featuring a modern **Apple / Adobe Lightroom-style web studio** powered by real **OpenCV** processing and a **TensorFlow/Keras CNN**. Upload your own photo or pick a suggested image, apply interactive editing tools to make classification harder, and watch how confidence shifts in real time.

> Designed around `DL_Project_Guide.docx` and the draft presentation by **Mohammad Alali** and **Hamad Azzam**.

---

## Project Structure

```text
cat-vs-dog-studio/
├── app.py                              # FastAPI server (serves UI + OpenCV API + CNN inference)
├── train.py                            # Full training, Run A/B/C tuning & evaluation pipeline
├── requirements.txt                    # Python dependencies
├── src/
│   ├── image_editor.py                 # OpenCV engine (Lightroom + Ch 1.3, Ch 2, Ch 5, Ch 5.2)
│   ├── model.py                        # Custom CNN & optional MobileNetV2 transfer learning
│   └── dataset_utils.py                # Kaggle / Hugging Face / local loader + 70/15/15 split
├── notebooks/
│   ├── 01_Train_Model_Colab.ipynb      # Train & evaluate on Google Colab T4 GPU
│   ├── 02_Run_WebApp_Colab.ipynb       # Launch the web studio live from Google Colab
│   └── 03_Kaggle_Pipeline.ipynb        # Run directly inside Kaggle Notebooks
├── templates/index.html                # Studio UI layout
├── static/
│   ├── css/studio.css                  # Apple / Lightroom darkroom styling
│   ├── js/studio.js                    # Interactive sliders, before/after compare & telemetry
│   └── samples/                        # 4 built-in cat & dog sample portraits
├── models/                             # Place trained cat_dog_cnn.keras here
└── outputs/                            # Generated metrics.json, loss/acc curves, confusion matrix
```

---

## Recommended Datasets (Do NOT Upload Datasets to GitHub)

GitHub has a **100 MB per-file limit** and isn't designed for 25,000+ images. Keep **only your code** on GitHub and download the dataset automatically inside **Google Colab** or **Kaggle**!

| Platform | Dataset | Size | Images | Notes |
| --- | --- | --- | --- | --- |
| **Kaggle** | [`bhavikjikadara/dog-and-cat-classification-dataset`](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset) | ~800 MB | 24,998 (50/50) | Clean `PetImages/Cat` & `PetImages/Dog` folders. **Best default.** |
| **Kaggle** | [`karakaggle/kaggle-cat-vs-dog-dataset`](https://www.kaggle.com/datasets/karakaggle/kaggle-cat-vs-dog-dataset) | 824 MB | 24,961 | Classic Microsoft/Petfinder subset. |
| **Kaggle** | [`princelv84/dogsvscats`](https://www.kaggle.com/datasets/princelv84/dogsvscats) | ~800 MB | 25,000 | Pre-split `train/` & `test/` folders. |
| **Hugging Face** | [`microsoft/cats_vs_dogs`](https://huggingface.co/datasets/microsoft/cats_vs_dogs) | 722 MB | 23,410 | Zero-auth download via `datasets` library; corrupt images dropped. |
| **Hugging Face** | [`Bingsu/Cat_and_Dog`](https://huggingface.co/datasets/Bingsu/Cat_and_Dog) | 228 MB | 10,000 | Smaller & faster for quick Colab experiments. |

---

## Quick Start: GitHub + Google Colab (Recommended)

1. **Upload this folder to a new GitHub repository** (e.g. `cat-vs-dog-studio`).
2. **Train the model on Colab GPU:**
   - Open `notebooks/01_Train_Model_Colab.ipynb` in Google Colab.
   - Select **Runtime → Change runtime type → T4 GPU**.
   - Replace `YOUR_USERNAME` with your GitHub username and run all cells.
   - Download `cat_dog_cnn.keras` and the plots in `outputs/`.
3. **Launch the Lightroom-Style Web App:**
   - Open `notebooks/02_Run_WebApp_Colab.ipynb` in Colab, upload `cat_dog_cnn.keras`, and run all cells.
   - Click the printed `https://*.trycloudflare.com` link to open the live studio!

## Quick Start: Run Locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open **http://localhost:8000** in your browser. Even before training a model, every OpenCV editing slider, preset, and Before/After split view works immediately in **Preview Mode**.

## Quick Start: Run Strictly on Kaggle

1. Create a new Kaggle Notebook and click **Add Input** → search `bhavikjikadara/dog-and-cat-classification-dataset`.
2. Turn on **GPU T4** and **Internet** in notebook settings.
3. Upload & run `notebooks/03_Kaggle_Pipeline.ipynb`.

---

## Course Concepts Integrated into the OpenCV Editor

| Course File | Implemented OpenCV Feature |
| --- | --- |
| **Ch 1.3** *(Sampling & Quantization)* | **Spatial Subsampling** (1×–12× pixelation/aliasing) & **Bit-Depth Quantization** (1-bit to 8-bit posterization, showing exact `2^b` intensity levels). |
| **Ch 2** *(Image Enhancement)* | **Brightness**, **Contrast**, **Highlights**, **Gamma Curve**, **Noise Injection** (Gaussian & Salt/Pepper), and **Sharpness**. |
| **Ch 5** *(Core Operations)* | **ROI Cropping** via NumPy slicing, **BGR Channel Gains** (split/scale/merge), **`cv2.copyMakeBorder`** padding (`CONSTANT`, `REFLECT`, `REFLECT_101`, `REPLICATE`, `WRAP`), **`cv2.medianBlur`** denoising, and live **`cv2.getTickCount()`** timing readout. |
| **Ch 5.2** *(Colorspaces & Geometry)* | **`cv2.cvtColor`** color spaces (RGB, Grayscale, HSV view), **Hue Shift**, **Interpolation Modes** (`INTER_LINEAR`, `INTER_AREA`, `INTER_CUBIC`), **Translation**, **Rotation**, **Affine Shear**, and **Perspective Tilt**. |

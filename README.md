# 🌿 Implement and Evaluate Neural Network Models on the Cassava Leaf Disease Classification Dataset

A deep learning project that implements and evaluates neural network models to classify cassava leaf diseases using **Custom CNN** and **MobileNetV2 Transfer Learning**, built and trained on Google Colab.

---

## 📌 Overview

Cassava is one of the most important food crops in the world, particularly across Africa and Asia. However, it is highly susceptible to viral diseases that can devastate crop yields and threaten food security for millions of smallholder farmers.

This project **implements and evaluates** two neural network approaches to automatically identify cassava leaf disease categories from images — enabling faster, scalable, and cost-effective disease detection in the field.

The notebook implements and compares three models:
- **Model 1** — A custom-built CNN trained from scratch
- **Model 2** — MobileNetV2 with ImageNet weights (Transfer Learning)
- **Model 3** — Fine-tuned MobileNetV2 (last 20 layers unfrozen)

---

## 📂 Dataset

- **Source:** [Cassava Leaf Disease Classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification) (Kaggle)
- **Format:** Image dataset with a `train.csv` label file
- **Classes:** 5 disease categories (label 0–4)
- Stored and accessed via **Google Drive** in Colab

---

## 🧠 Models Implemented

### Model 1 — Custom CNN

| Layer | Details |
|---|---|
| Conv2D + MaxPool | 64 filters, 3×3, ReLU |
| Conv2D + MaxPool | 128 filters, 3×3, ReLU |
| Conv2D + MaxPool | 128 filters, 3×3, ReLU |
| Dense + Dropout | 128 units, 0.5 dropout |
| Output | 5 units, Softmax |

### Model 2 — MobileNetV2 Transfer Learning
- Pre-trained on **ImageNet** (base layers frozen)
- Custom head: `GlobalAveragePooling2D → Dense(128) → Dropout(0.3) → Dense(5, Softmax)`
- Fast convergence with fewer trainable parameters

### Model 3 — Fine-Tuned MobileNetV2
- Last **20 layers** of MobileNetV2 unfrozen for domain-specific learning
- Lower learning rate: `lr = 1e-5` to avoid catastrophic forgetting
- Best expected accuracy among the three models

---

## ⚙️ Training Configuration

| Setting | Value |
|---|---|
| Image Size | 128 × 128 |
| Batch Size | 64 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Max Epochs | 50 |
| Early Stopping | Patience = 3 (monitors val_loss) |
| Class Weights | Balanced (computed via sklearn) |
| Validation Split | 20% |
| Data Augmentation | Rotation, Zoom, Horizontal Flip |

---

## 📊 Evaluation

All three models are evaluated on the validation set. Accuracy and loss curves are plotted side by side for comparison.

```
Custom CNN         : x.xxxx accuracy
MobileNetV2        : x.xxxx accuracy
Fine-tuned Model   : x.xxxx accuracy
```

> Plots include Validation Accuracy and Validation Loss across epochs for all models.

---

## 🛠️ Tech Stack

- Python 3
- TensorFlow / Keras
- Scikit-learn
- Pandas, NumPy
- Matplotlib
- Google Colab + Google Drive

---

## 🚀 How to Run — Step-by-Step Setup Guide

---

### 🔐 Step 1 — Download the Dataset from Kaggle

> ⚠️ You must be logged in to Kaggle before you can download the dataset.

1. Go to the dataset page:
   👉 **[https://www.kaggle.com/competitions/cassava-leaf-disease-classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification)**

2. If you are not logged in, click **Sign In** at the top right corner

3. **Register / Log in** using:
   - Your **Email address**, OR
   - Your **Mobile number**
   - Complete the verification step if prompted (OTP via mobile / email)

4. Once logged in, scroll down to the **Data** tab on the competition page

5. Click **"Join Competition"** (if you haven't already) to accept the rules

6. Click the **Download All** button to download the full dataset as a `.zip` file

   > 📦 The downloaded file will be named `cassava-leaf-disease-classification.zip`

---

### ☁️ Step 2 — Upload the ZIP File to Google Drive (Do NOT Extract)

> ⚠️ Upload the `.zip` file **as-is**. Do **not** unzip or extract it on your computer.

1. Open **[Google Drive](https://drive.google.com)** and sign in with your Google account

2. Navigate to **My Drive** (the root folder)

3. Click **+ New → File upload**

4. Select the downloaded `cassava-leaf-disease-classification.zip` file from your computer

5. Wait for the upload to finish completely

6. ✅ Confirm the zip file is visible at this exact location:
   ```
   My Drive/cassava-leaf-disease-classification.zip
   ```

   > 💡 Do **not** place it inside any subfolder — the notebook code expects it at the root of My Drive.

---

### 💻 Step 3 — Open the Notebook in Google Colab and Run

1. Upload `Part_A__.ipynb` to your Google Drive

2. Right-click the file in Google Drive → **Open with → Google Colaboratory**

   > If Colab is not listed, click **"Connect more apps"** and search for and install **Google Colaboratory**

3. Once the notebook is open in Colab, enable GPU for faster training:
   - Go to **Runtime → Change runtime type**
   - Set **Hardware accelerator** to **GPU**
   - Click **Save**

4. Now run the notebook:
   - Click **Runtime → Run all** from the top menu, OR
   - Run cells one by one using **Shift + Enter**

5. When the **Google Drive mount** prompt appears:
   - Click **"Connect to Google Drive"**
   - Select your Google account and click **Allow**

6. The notebook will automatically:
   - 📂 Locate the zip file in your Drive
   - 📦 Extract it into Colab's local environment
   - ⚖️ Compute class weights for balanced training
   - 🏋️ Train all three models (Custom CNN, MobileNetV2, Fine-tuned)
   - 📊 Display accuracy and loss comparison plots

   > ⏱️ Total training time is approximately **10–30 minutes** depending on GPU availability in Colab.

---

## 📁 Project Structure

```
📦 cassava-leaf-disease-classification
 ┣ 📓 Part_A__.ipynb       # Main notebook (implement & evaluate models)
 ┗ 📄 README.md            # Project documentation & setup guide
```

---

## 📝 License

This project is for educational purposes. The dataset is provided by Kaggle and subject to their competition terms and rules.

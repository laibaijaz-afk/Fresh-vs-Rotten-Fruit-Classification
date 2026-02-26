import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import json
import numpy as np
from tensorflow import keras
from PIL import ImageTk
from tkinter import ttk

IMG_SIZE = (224, 224)

SAVE_DIR = Path("saved_models")
MODEL_PATH = SAVE_DIR / "fruit_model.keras"
NAMES_PATH = SAVE_DIR / "class_names.json"

# --- Global caches (memory) ---
MODEL_CACHE = None
CLASS_NAMES_CACHE = None

def get_model_and_classes():
    global MODEL_CACHE, CLASS_NAMES_CACHE

    # 1) Already in memory
    if MODEL_CACHE is not None and CLASS_NAMES_CACHE is not None:
        return MODEL_CACHE, CLASS_NAMES_CACHE

    # 2) Load from disk
    if MODEL_PATH.exists() and NAMES_PATH.exists():
        model = keras.models.load_model(MODEL_PATH)
        with open(NAMES_PATH, "r") as f:
            class_names = json.load(f)

        MODEL_CACHE = model
        CLASS_NAMES_CACHE = class_names
        return MODEL_CACHE, CLASS_NAMES_CACHE

    # 3) Not found
    raise FileNotFoundError(
        f"Saved model not found.\nExpected:\n- {MODEL_PATH}\n- {NAMES_PATH}\n\nTrain + save the model first."
    )

def parse_label(cls_name: str):
    """
    Converts class label like 'freshapples' or 'rottenbanana' into:
    fruit='Apple/Banana/...' and freshness='Fresh/Rotten'
    """
    s = cls_name.lower()

    freshness = "Rotten" if "rotten" in s else "Fresh"

    # remove fresh/rotten tokens
    fruit_part = s.replace("rotten", "").replace("fresh", "").strip()

    # normalize common plurals (adjust if your dataset uses different names)
    if fruit_part in ["apple", "apples"]:
        fruit = "Apple"
    elif fruit_part in ["banana", "bananas"]:
        fruit = "Banana"
    else:
        fruit = fruit_part.capitalize() if fruit_part else "Unknown"

    return fruit, freshness

def predict_image(path, model, class_names):
    img = keras.utils.load_img(path, target_size=IMG_SIZE)
    arr = keras.utils.img_to_array(img).astype("float32")  # 0..255
    x = np.expand_dims(arr, axis=0)

    # IMPORTANT: no preprocess_input here (your saved model already contains it)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return img, class_names[idx], float(probs[idx]), probs

def show_loading():
    status_text.set("Wait, I am classifying...")
    progress_bar.pack(pady=(0, 20))   # show only when needed
    progress_bar.start(10)            # animate
    root.update_idletasks()

def hide_loading():
    progress_bar.stop()
    progress_bar.pack_forget()        # hide after done
    status_text.set("")
    root.update_idletasks()

def open_image():
    try:
        model, class_names = get_model_and_classes()
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return

    path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.png *.jpg *.jpeg")]
    )
    if not path:
        return

    show_loading()

    try:
        img, cls_name, conf, probs = predict_image(path, model, class_names)
    except Exception as e:
        hide_loading()
        messagebox.showerror("Prediction Error", str(e))
        return

    hide_loading()

    fruit, freshness = parse_label(cls_name)

    # ---- Display image ----
    display_img = img.copy()
    display_img.thumbnail((350, 350))
    tk_img = ImageTk.PhotoImage(display_img)
    image_label.configure(image=tk_img)
    image_label.image = tk_img

    # ---- Result text ----
    result_text.set(
        f"Fruit: {fruit}\n"
        f"Fresh / Rotten: {freshness}\n"
        f"Confidence: {conf:.3f}"
    )

    # ---- Top-3 probabilities ----
    top3 = np.argsort(probs)[::-1][:3]
    lines = [f"{class_names[i]}: {probs[i]:.3f}" for i in top3]
    probs_text.set("Top-3 predictions:\n" + "\n".join(lines))

# ---------- GUI ----------
root = tk.Tk()
root.title("Fruit Classifier")
root.geometry("800x600")
root.configure(bg="white")

# ----- Header -----
header = tk.Label(
    root,
    text="Welcome to Fruit Classifier",
    font=("Helvetica", 22, "bold"),
    bg="white",
    fg="#2c3e50"
)
header.pack(pady=(30, 5))

subheader = tk.Label(
    root,
    text="Please select a fruit image to classify as fresh or rotten",
    font=("Helvetica", 13),
    bg="white",
    fg="#555555"
)
subheader.pack(pady=(0, 25))

# ----- Button -----
btn = tk.Button(
    root,
    text="Select Image",
    command=open_image,
    font=("Helvetica", 14, "bold"),
    bg="#3498db",
    fg="white",
    activebackground="#2980b9",
    activeforeground="white",
    padx=20,
    pady=10,
    relief="flat"
)
btn.pack(pady=10)

# ----- Loading Indicator -----
status_text = tk.StringVar(value="")

status_label = tk.Label(
    root,
    textvariable=status_text,
    font=("Helvetica", 12, "italic"),
    bg="white",
    fg="#888888"
)
status_label.pack(pady=(10, 5))

progress_bar = ttk.Progressbar(
    root,
    mode="indeterminate",
    length=300
)
# IMPORTANT: do NOT pack here → hidden by default

# ----- Image Preview -----
image_label = tk.Label(root, bg="white")
image_label.pack(pady=20)

# ----- Result Text -----
result_text = tk.StringVar(value="")
result_label = tk.Label(
    root,
    textvariable=result_text,
    font=("Helvetica", 14),
    bg="white",
    fg="#2c3e50",
    justify="center"
)
result_label.pack(pady=10)

# ----- Probability Text -----
probs_text = tk.StringVar(value="")
probs_label = tk.Label(
    root,
    textvariable=probs_text,
    font=("Helvetica", 12),
    bg="white",
    fg="#555555",
    justify="center"
)
probs_label.pack(pady=5)

root.mainloop()

import os
import shutil
import random
from glob import glob

def ekle(kaynak, hedef_ana, etiket, prefix, oran=0.8, limit=None):
    dosyalar = glob(os.path.join(kaynak, "*"))
    dosyalar = [d for d in dosyalar if d.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]

    random.shuffle(dosyalar)

    if limit is not None:
        dosyalar = dosyalar[:limit]

    split = int(len(dosyalar) * oran)

    train = dosyalar[:split]
    val = dosyalar[split:]

    train_hedef = os.path.join(hedef_ana, "train", etiket)
    val_hedef = os.path.join(hedef_ana, "val", etiket)

    os.makedirs(train_hedef, exist_ok=True)
    os.makedirs(val_hedef, exist_ok=True)

    for i, d in enumerate(train):
        ext = os.path.splitext(d)[1].lower()
        yeni = f"{prefix}_train_{i}{ext}"
        shutil.copy(d, os.path.join(train_hedef, yeni))

    for i, d in enumerate(val):
        ext = os.path.splitext(d)[1].lower()
        yeni = f"{prefix}_val_{i}{ext}"
        shutil.copy(d, os.path.join(val_hedef, yeni))

    print(prefix, "eklendi:", len(train), "train,", len(val), "val")


hedef = "C:\\Users\\benme\\Desktop\\makine_proje\\final_dataset"

# REAL DATASETLER
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\human\\real_and_fake_face\\training_real", hedef, "real", "face_real", limit=4000)
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\cifake\\test\\REAL", hedef, "real", "cifake_real", limit=500)

# Intel real görseller
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\intel_image\\seg_train\\seg_train\\buildings", hedef, "real", "intel_buildings", limit=1500)
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\intel_image\\seg_train\\seg_train\\forest", hedef, "real", "intel_forest", limit=1500)
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\intel_image\\seg_train\\seg_train\\glacier", hedef, "real", "intel_glacier", limit=1500)
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\intel_image\\seg_train\\seg_train\\mountain", hedef, "real", "intel_mountain", limit=1500)
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\intel_image\\seg_train\\seg_train\\sea", hedef, "real", "intel_sea", limit=1500)
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\intel_image\\seg_train\\seg_train\\street", hedef, "real", "intel_street", limit=1500)

# CelebA real insan yüzleri
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\real-human\\img_align_celeba\\img_align_celeba", hedef, "real", "celeba", limit=4000)

# Natural Images real görseller
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\airplane", hedef, "real", "natural_airplane")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\car", hedef, "real", "natural_car")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\cat", hedef, "real", "natural_cat")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\dog", hedef, "real", "natural_dog")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\flower", hedef, "real", "natural_flower")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\fruit", hedef, "real", "natural_fruit")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\motorbike", hedef, "real", "natural_motorbike")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\natural image\\natural_images\\person", hedef, "real", "natural_person")


# FAKE DATASETLER
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\human\\real_and_fake_face\\training_fake", hedef, "fake", "face_fake", limit=6000)
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\cifake\\test\\FAKE", hedef, "fake", "cifake_fake", limit=500)

# DiffusionDB fake görseller
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000001", hedef, "fake", "diffusion1")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000002", hedef, "fake", "diffusion2")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000003", hedef, "fake", "diffusion3")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000004", hedef, "fake", "diffusion4")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000005", hedef, "fake", "diffusion5")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000006", hedef, "fake", "diffusion6")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000007", hedef, "fake", "diffusion7")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000008", hedef, "fake", "diffusion8")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000009", hedef, "fake", "diffusion9")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000010", hedef, "fake", "diffusion10")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000011", hedef, "fake", "diffusion11")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000012", hedef, "fake", "diffusion12")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000013", hedef, "fake", "diffusion13")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000014", hedef, "fake", "diffusion14")
ekle("C:\\Users\\benme\\Desktop\\makine_proje\\images\\part-000015", hedef, "fake", "diffusion15")

print("Dataset hazırlama tamamlandı.")
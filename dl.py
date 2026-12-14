from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import pandas as pd
from pathlib import Path
import torch
import time
from tqdm import tqdm
import os
os.environ["HF_HOME"] = "./hf_cache"
# Otomatis pakai GPU kalau tersedia (CUDA), fallback ke CPU kalau tidak
# (RX 570 tidak terdeteksi di sini karena bukan CUDA/NVIDIA — akan jalan di CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
# model = BlipForConditionalGeneration.from_pretrained(
#     "Salesforce/blip-image-captioning-base"
# ).to(device)
# model.eval()

paths = "train_1/"
data = pd.read_csv("training_set.csv")
datas = [[]]
counting = 0
arr = 0
for i in data['filename']:
    if counting == 100:
        datas.append([])
        counting = 0
        arr += 1
    elif counting < 100:
        datas[arr].append(i)
        counting += 1
print(len(datas))
N_CAPTIONS = 5

start_time = time.time()
processed = 0

# Uncomment if want to run

# for i in tqdm(data['filename'], desc="Generating captions"):
#     file_path = Path(paths) / i
#     if not file_path.exists():
#         break  # 'continue' dipakai, bukan 'break', agar file lain yang hilang tidak menghentikan seluruh loop

#     image = Image.open(file_path).convert("RGB")
#     label = data['label'][data['filename'] == i].values[0]

#     inputs = processor(image, return_tensors="pt").to(device)

#     with torch.no_grad():
#         out_ids = model.generate(
#             **inputs,
#             do_sample=True,       # sampling, bukan greedy, supaya 5 caption bervariasi
#             top_p=0.9,
#             max_length=30,
#             num_return_sequences=N_CAPTIONS,
#         )

#     captions = [processor.decode(o, skip_special_tokens=True).strip() for o in out_ids]

#     # BLIP tidak "membaca" label spesies dari prompt teks seperti Gemini,
#     # jadi label kita sisipkan manual ke salah satu caption agar tetap ada
#     # caption yang menyebut nama spesies (menyamai aturan #2 di prompt Gemini)
#     captions[0] = f"A photo of a {label} butterfly. " + captions[0]

#     with open("response_blip.txt", "a") as f:
#         f.write(f"{i}:\n")
#         for n, c in enumerate(captions, 1):
#             f.write(f"{n}. {c}\n")
#         f.write("\n")

#     processed += 1

# elapsed = time.time() - start_time
# print(f"Selesai: {processed} gambar dalam {elapsed/60:.1f} menit "
#       f"(~{elapsed/max(processed,1):.2f} detik/gambar).")
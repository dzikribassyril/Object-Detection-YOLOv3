---
title: Project Akhir PACD YOLOv3
sdk: gradio
app_file: app.py
python_version: 3.10
pinned: false
---

# Project Akhir PACD - Object Detection YOLOv3

Project ini mengimplementasikan instruksi dari PDF **Python Image Processing Cookbook 2020, Chapter 8: Object Detection with YOLO V3**. Program memakai model YOLOv3 pretrained pada dataset MS-COCO, memproses gambar dengan OpenCV DNN, melakukan non-maximum suppression, lalu menyimpan gambar hasil deteksi beserta ringkasan JSON.

## Demo Online

Aplikasi Gradio sudah dideploy di Hugging Face Spaces:

[https://huggingface.co/spaces/dzikribm/Object_Detection_YOLOv3](https://huggingface.co/spaces/dzikribm/Object_Detection_YOLOv3)

## Struktur Folder

```text
.
├── images/                 # gambar input
├── models/yolov3/          # cfg, weights, dan nama kelas COCO
├── outputs/                # gambar hasil dan JSON deteksi
├── Screenshoot/            # screenshot aplikasi dan hasil pengujian
├── src/
│   ├── download_assets.py  # unduh cfg, weights, dan sample image
│   └── yolo_detector.py    # program utama object detection
├── laporan.md              # ringkasan teori dan alur kerja
└── requirements.txt
```

## Cara Menjalankan

1. Pastikan dependency tersedia.

```bash
python -m pip install -r requirements.txt
```

2. Unduh model YOLOv3 dan gambar contoh.

```bash
python src/download_assets.py
```

3. Jalankan deteksi.

```bash
python src/yolo_detector.py
```

4. Jalankan dengan gambar sendiri.

```bash
python src/yolo_detector.py --input images/nama_gambar.jpg --output outputs/hasil.jpg
```

## Menjalankan Aplikasi Gradio

Project ini juga menyediakan aplikasi web lokal dengan Gradio:

```bash
python app.py
```

Buka URL yang muncul di terminal, biasanya:

```text
http://127.0.0.1:7860
```

Alur aplikasi:

1. Klik `Pakai Sample dog.jpg` untuk mencoba sample bawaan, atau upload gambar sendiri.
2. Atur `Confidence Threshold` dan `NMS Threshold`.
3. Klik `Detect`.
4. Lihat gambar hasil bounding box.
5. Lihat tabel objek terdeteksi dan detail JSON.

## Parameter Penting

- `--confidence`: ambang confidence, default `0.5`.
- `--nms`: ambang non-maximum suppression, default `0.4`.
- `--width` dan `--height`: ukuran input network, default `416 x 416`.
- `--json`: lokasi file ringkasan deteksi.

## Output

- Gambar hasil anotasi: `outputs/dog_yolov3.jpg`
- Ringkasan deteksi: `outputs/detections.json`

## Contoh Hasil

Tampilan awal aplikasi:

![Tampilan awal aplikasi](Screenshoot/image_1.png)

Hasil deteksi pada sample `dog.jpg`:

![Hasil deteksi pada aplikasi](Screenshoot/image_3.png)

Output gambar anotasi:

![Output hasil deteksi dog.jpg](Screenshoot/hasil_dog.webp)

Pada sample `dog.jpg`, model mendeteksi objek `dog`, `bicycle`, dan `truck` dengan confidence tinggi.

## Catatan Implementasi

Alur program mengikuti PDF:

1. Load nama kelas COCO.
2. Load `yolov3.cfg` dan `yolov3.weights` menggunakan `cv2.dnn.readNetFromDarknet()`.
3. Ubah gambar menjadi blob dengan `cv2.dnn.blobFromImage()`.
4. Lakukan forward pass pada output layer YOLOv3.
5. Filter prediksi berdasarkan confidence.
6. Jalankan `cv2.dnn.NMSBoxes()` untuk menghapus bounding box yang redundan.
7. Gambar bounding box dan label pada image output.

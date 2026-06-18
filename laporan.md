# Laporan Ringkas: Object Detection dengan YOLOv3

## Tujuan

Tujuan project ini adalah membuat program pendeteksi objek pada gambar menggunakan YOLOv3 sesuai instruksi PDF. Program harus mampu membaca gambar input, mengenali objek berdasarkan model pretrained MS-COCO, menampilkan bounding box, label kelas, dan confidence, lalu menyimpan hasilnya.

## Dasar Teori

YOLO atau You Only Look Once adalah metode object detection berbasis deep learning yang melakukan deteksi dalam satu kali forward pass. Berbeda dari pendekatan region-based yang mencari kandidat region terlebih dahulu, YOLO langsung memprediksi bounding box dan kelas objek dari citra input.

YOLOv3 menggunakan backbone Darknet-53 dan melakukan deteksi pada tiga skala feature map. Hal ini membuat YOLOv3 lebih baik dalam mendeteksi objek dengan ukuran berbeda, termasuk objek kecil. Model yang digunakan pada project ini adalah model pretrained pada dataset MS-COCO yang memiliki 80 kelas objek.

## Metode

Langkah kerja program:

1. Menentukan parameter awal: confidence threshold `0.5`, NMS threshold `0.4`, dan input network `416 x 416`.
2. Membaca daftar kelas dari `models/yolov3/coco_classes.txt`.
3. Membaca konfigurasi dan bobot pretrained YOLOv3 dari `yolov3.cfg` dan `yolov3.weights`.
4. Membaca gambar input dan mengubahnya menjadi blob dengan normalisasi skala `1/255`.
5. Melakukan forward pass untuk mendapatkan prediksi dari output layer.
6. Mengambil class confidence tertinggi untuk setiap prediksi.
7. Membuang prediksi dengan confidence rendah.
8. Menerapkan non-maximum suppression untuk menghapus bounding box yang saling bertumpuk.
9. Menggambar bounding box, label, dan confidence pada gambar output.

## File Program

- `src/download_assets.py`: mengunduh file model dan gambar contoh.
- `src/yolo_detector.py`: program utama deteksi objek.
- `models/yolov3/coco_classes.txt`: daftar 80 kelas COCO.
- `outputs/detections.json`: ringkasan hasil deteksi dalam format JSON.

## Cara Uji

```bash
python src/download_assets.py
python src/yolo_detector.py
```

Untuk gambar lain:

```bash
python src/yolo_detector.py --input images/gambar.jpg --output outputs/gambar_hasil.jpg
```

## Kesimpulan

Project berhasil mengimplementasikan object detection YOLOv3 dengan OpenCV DNN. Program menghasilkan gambar yang sudah diberi bounding box serta file JSON yang berisi label objek, confidence, dan koordinat bounding box.

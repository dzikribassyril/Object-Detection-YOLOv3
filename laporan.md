# Laporan: Object Detection dengan YOLOv3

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
- `app.py`: aplikasi web Gradio untuk upload gambar, menjalankan deteksi, dan menampilkan hasil.
- `models/yolov3/coco_classes.txt`: daftar 80 kelas COCO.
- `outputs/detections.json`: ringkasan hasil deteksi dalam format JSON.
- `Screenshoot/`: dokumentasi tampilan aplikasi dan hasil pengujian.

## Demo Aplikasi

Aplikasi sudah dideploy ke Hugging Face Spaces dan dapat diakses melalui link berikut:

[https://huggingface.co/spaces/dzikribm/Object_Detection_YOLOv3](https://huggingface.co/spaces/dzikribm/Object_Detection_YOLOv3)

Pada aplikasi, pengguna dapat menggunakan sample `dog.jpg` atau mengunggah gambar sendiri, mengatur nilai confidence threshold dan NMS threshold, kemudian melihat hasil deteksi dalam bentuk gambar bounding box, tabel objek, dan detail JSON.

## Cara Uji

```bash
python src/download_assets.py
python src/yolo_detector.py
```

Untuk gambar lain:

```bash
python src/yolo_detector.py --input images/gambar.jpg --output outputs/gambar_hasil.jpg
```

## Hasil Pengujian

Pengujian dilakukan menggunakan gambar sample `dog.jpg` dengan parameter confidence threshold `0.5` dan NMS threshold `0.4`. Model berhasil mendeteksi tiga objek utama, yaitu `dog`, `bicycle`, dan `truck`.

| No | Label | Confidence | Keterangan |
|---:|---|---:|---|
| 1 | dog | 99.79% | Anjing pada bagian depan gambar |
| 2 | bicycle | 99.01% | Sepeda di tengah gambar |
| 3 | truck | 93.69% | Mobil/truck putih di latar belakang |

Hasil tersebut menunjukkan bahwa model YOLOv3 mampu mengenali beberapa objek dalam satu gambar dan memberi bounding box pada posisi objek yang terdeteksi.

## Screenshot Aplikasi

Tampilan awal aplikasi Gradio:

![Tampilan awal aplikasi](Screenshoot/image_1.png)

Sample `dog.jpg` setelah dimasukkan ke aplikasi:

![Input sample dog.jpg](Screenshoot/image_2.png)

Hasil deteksi pada aplikasi, termasuk bounding box, ringkasan, tabel, dan JSON:

![Hasil deteksi pada aplikasi](Screenshoot/image_3.png)

Gambar output hasil anotasi:

![Output hasil deteksi dog.jpg](Screenshoot/hasil_dog.webp)

## Keterbatasan

- Model hanya dapat mengenali kelas objek yang tersedia pada dataset MS-COCO.
- Akurasi dapat menurun jika gambar terlalu gelap, blur, objek terlalu kecil, atau objek saling menutupi.
- Waktu inferensi lebih lambat jika dijalankan di CPU dibandingkan GPU.

## Daftar Pustaka

- Python Image Processing Cookbook 2020, Chapter 8: Object Detection with YOLO V3.
- Joseph Redmon dan Ali Farhadi, "YOLOv3: An Incremental Improvement", 2018.
- Microsoft COCO Dataset, [https://cocodataset.org](https://cocodataset.org).
- OpenCV DNN Module, [https://docs.opencv.org](https://docs.opencv.org).
- Gradio Documentation, [https://www.gradio.app/docs](https://www.gradio.app/docs).
- Hugging Face Spaces Documentation, [https://huggingface.co/docs/hub/spaces](https://huggingface.co/docs/hub/spaces).

## Kesimpulan

Project berhasil mengimplementasikan object detection YOLOv3 dengan OpenCV DNN. Program menghasilkan gambar yang sudah diberi bounding box serta file JSON yang berisi label objek, confidence, dan koordinat bounding box. Selain dapat dijalankan secara lokal melalui command line, project juga menyediakan antarmuka Gradio dan sudah dideploy ke Hugging Face Spaces sehingga lebih mudah diuji oleh pengguna.

## Getting Ready

Bagian ini menjelaskan persiapan yang diperlukan sebelum menjalankan proyek object detection menggunakan YOLOv3.

Software dan library yang digunakan:

- Python
- OpenCV
- NumPy
- Gradio
- Model YOLOv3 pretrained

Komponen yang diperlukan:

- File konfigurasi arsitektur YOLOv3.
- File bobot model YOLOv3 pretrained.
- Daftar nama kelas objek dari dataset MS-COCO.
- Gambar input yang akan diuji.

Sumber eksternal asset yang digunakan:

| Asset | Keterangan | Link |
|---|---|---|
| YOLOv3 configuration | File konfigurasi arsitektur YOLOv3 | [https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg](https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg) |
| YOLOv3 pretrained weights | Bobot model YOLOv3 pretrained | [https://pjreddie.com/media/files/yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) |
| YOLOv3 weights mirror | Link cadangan jika link utama bermasalah | [https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/download](https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/download) |
| Sample image `dog.jpg` | Gambar contoh dari repository Darknet | [https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg](https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg) |
| MS-COCO Dataset | Dataset asal kelas objek dan pelatihan model | [https://cocodataset.org](https://cocodataset.org) |

Model yang digunakan adalah YOLOv3 dengan ukuran input `416 x 416`. Model ini sudah dilatih sebelumnya menggunakan dataset MS-COCO, sehingga dapat mengenali 80 kelas objek umum seperti manusia, sepeda, mobil, anjing, kucing, truk, dan lain-lain.

Pada implementasi ini, program dibuat agar dapat membaca gambar, menjalankan deteksi objek, menampilkan bounding box, menampilkan label kelas, menghitung confidence score, dan menyimpan hasil deteksi.

Parameter awal yang digunakan mengikuti referensi buku:

```python
conf_threshold = 0.5
nms_threshold = 0.4
width = 416
height = 416
```

Keterangan parameter:

- `conf_threshold = 0.5` digunakan untuk membuang prediksi dengan confidence rendah.
- `nms_threshold = 0.4` digunakan pada Non-Maximum Suppression untuk menghapus bounding box yang saling bertumpuk.
- `width = 416` dan `height = 416` adalah ukuran input gambar yang diberikan ke jaringan YOLOv3.

## How To Do It

Berikut langkah-langkah implementasi object detection dengan YOLOv3 menggunakan OpenCV.

1. Unduh asset model YOLOv3 dan gambar contoh.

   Model YOLOv3 pretrained dapat diperoleh dari halaman resmi Darknet YOLO. File yang dibutuhkan adalah konfigurasi model, bobot pretrained, dan daftar kelas COCO.

2. Load daftar kelas objek dari file kelas COCO.

   ```python
   with open(classes_file, "rt") as f:
       classes = f.read().rstrip("\n").split("\n")
   ```

   File ini berisi 80 kelas objek dari MS-COCO, seperti `person`, `bicycle`, `car`, `dog`, `truck`, dan lain-lain.

3. Load konfigurasi dan bobot pretrained YOLOv3.

   ```python
   net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
   net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
   net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
   ```

4. Ambil nama output layer dari jaringan YOLOv3.

   ```python
   def get_output_layers(net):
       layer_names = net.getLayerNames()
       output_layers = np.array(net.getUnconnectedOutLayers()).reshape(-1)
       return [layer_names[int(layer_id) - 1] for layer_id in output_layers]
   ```

5. Baca gambar input dan ubah menjadi blob.

   ```python
   image = cv2.imread("gambar_uji.jpg")
   blob = cv2.dnn.blobFromImage(
       image,
       scalefactor=1 / 255.0,
       size=(416, 416),
       mean=(0, 0, 0),
       swapRB=True,
       crop=False,
   )
   ```

6. Jalankan forward pass pada model YOLOv3.

   ```python
   net.setInput(blob)
   outputs = net.forward(get_output_layers(net))
   ```

7. Lakukan post-processing pada hasil prediksi.

   Pada tahap ini program mengambil class confidence tertinggi, membuang prediksi dengan confidence rendah, menerapkan Non-Maximum Suppression, lalu menggambar bounding box pada gambar.

8. Tampilkan hasil deteksi pada gambar.

   Hasil akhir berupa gambar yang sudah diberi bounding box, label objek, dan confidence score.

9. Simpan hasil deteksi.

   Hasil dapat disimpan dalam bentuk gambar anotasi dan ringkasan data deteksi. Ringkasan ini berisi label objek, confidence, serta posisi bounding box.

10. Buat antarmuka aplikasi.

    Pada proyek ini, aplikasi sederhana dibuat menggunakan Gradio agar pengguna dapat mengunggah gambar, mengatur confidence threshold dan NMS threshold, lalu melihat hasil deteksi secara langsung.

Potongan script utama yang digunakan dalam implementasi:

```python
import cv2
import numpy as np

conf_threshold = 0.5
nms_threshold = 0.4
width = 416
height = 416
```

Script untuk memuat model YOLOv3:

```python
net = cv2.dnn.readNetFromDarknet(model_configuration, model_weights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
```

Script untuk mengambil output layer YOLOv3:

```python
def get_output_layers(net):
    layer_names = net.getLayerNames()
    output_layers = np.array(net.getUnconnectedOutLayers()).reshape(-1)
    return [layer_names[int(layer_id) - 1] for layer_id in output_layers]
```

Script untuk melakukan deteksi pada gambar:

```python
image = cv2.imread("gambar_uji.jpg")

blob = cv2.dnn.blobFromImage(
    image,
    scalefactor=1 / 255.0,
    size=(width, height),
    mean=(0, 0, 0),
    swapRB=True,
    crop=False,
)

net.setInput(blob)
outputs = net.forward(get_output_layers(net))
```

Script untuk melakukan post-processing hasil prediksi:

```python
class_ids = []
confidences = []
boxes = []

for output in outputs:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > conf_threshold:
            center_x = int(detection[0] * image_width)
            center_y = int(detection[1] * image_height)
            box_width = int(detection[2] * image_width)
            box_height = int(detection[3] * image_height)

            left = int(center_x - box_width / 2)
            top = int(center_y - box_height / 2)

            class_ids.append(class_id)
            confidences.append(float(confidence))
            boxes.append([left, top, box_width, box_height])

indices = cv2.dnn.NMSBoxes(
    boxes,
    confidences,
    conf_threshold,
    nms_threshold,
)
```

Script untuk menggambar bounding box dan label:

```python
for index in np.array(indices).reshape(-1):
    left, top, box_width, box_height = boxes[index]
    label = classes[class_ids[index]]
    confidence = confidences[index]

    cv2.rectangle(
        image,
        (left, top),
        (left + box_width, top + box_height),
        color=(0, 255, 0),
        thickness=2,
    )

    cv2.putText(
        image,
        f"{label}: {confidence * 100:.2f}%",
        (left, top - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
```

Script sederhana untuk antarmuka aplikasi:

```python
import gradio as gr

with gr.Blocks(title="YOLOv3 Object Detection") as demo:
    input_image = gr.Image(label="Upload Gambar", type="numpy")
    confidence_slider = gr.Slider(0.1, 0.95, value=0.5, label="Confidence Threshold")
    nms_slider = gr.Slider(0.1, 0.9, value=0.4, label="NMS Threshold")
    detect_button = gr.Button("Detect")
    output_image = gr.Image(label="Hasil Bounding Box")

    detect_button.click(
        fn=run_detection,
        inputs=[input_image, confidence_slider, nms_slider],
        outputs=output_image,
    )

demo.launch()
```

## How It Works

Proses kerja program dimulai dari pembacaan gambar input. Gambar tersebut kemudian diubah menjadi blob menggunakan fungsi `cv2.dnn.blobFromImage()`. Blob adalah format input 4D yang dibutuhkan oleh model deep learning pada OpenCV DNN.

Setelah blob dibuat, fungsi `net.setInput()` digunakan untuk memasukkan blob ke jaringan YOLOv3. Kemudian `net.forward()` menjalankan forward pass dan menghasilkan output dari layer deteksi.

Setiap output dari YOLOv3 berisi informasi bounding box, objectness score, dan skor kelas. Program mengambil skor kelas tertinggi menggunakan `np.argmax()`. Jika confidence lebih besar dari `conf_threshold`, prediksi tersebut disimpan sebagai kandidat deteksi.

Koordinat bounding box yang dihasilkan YOLO berbentuk relatif terhadap ukuran gambar. Program mengubah nilai tersebut menjadi koordinat piksel:

- `center_x` dan `center_y` menentukan titik tengah bounding box.
- `width` dan `height` menentukan ukuran bounding box.
- `left` dan `top` menentukan posisi awal bounding box pada gambar.

Setelah semua kandidat bounding box dikumpulkan, program menjalankan `cv2.dnn.NMSBoxes()`. Non-Maximum Suppression digunakan untuk menghapus bounding box yang saling bertumpuk dan hanya mempertahankan bounding box terbaik berdasarkan confidence.

Bounding box yang lolos NMS kemudian digambar pada gambar output menggunakan OpenCV. Program juga menambahkan label kelas dan confidence score. Hasil akhir disimpan sebagai gambar anotasi dan file JSON.

Contoh isi informasi deteksi yang disimpan:

```json
{
  "label": "dog",
  "confidence": 0.9979,
  "left": 121,
  "top": 219,
  "width": 196,
  "height": 320
}
```

## There's More

Model pretrained yang digunakan berasal dari pelatihan pada dataset MS-COCO. Dataset ini memiliki 80 kelas objek umum. Karena itu, model hanya dapat mengenali objek yang termasuk dalam kelas COCO.

Pengujian dilakukan menggunakan gambar sample `dog.jpg` dengan parameter:

- Confidence threshold: `0.5`
- NMS threshold: `0.4`
- Input size: `416 x 416`

Hasil deteksi utama:

| No | Label | Confidence | Keterangan |
|---:|---|---:|---|
| 1 | dog | 99.79% | Anjing pada bagian depan gambar |
| 2 | bicycle | 99.01% | Sepeda di bagian tengah gambar |
| 3 | truck | 93.69% | Kendaraan putih pada latar belakang |

Hasil tersebut menunjukkan bahwa YOLOv3 dapat mendeteksi beberapa objek dalam satu gambar dan memberi bounding box pada masing-masing objek.

Selain program command line, proyek ini juga dikembangkan menjadi aplikasi web menggunakan Gradio. Aplikasi tersebut memudahkan pengguna untuk mencoba object detection tanpa harus mengetik perintah terminal.

Link demo aplikasi:

[https://huggingface.co/spaces/dzikribm/Object_Detection_YOLOv3](https://huggingface.co/spaces/dzikribm/Object_Detection_YOLOv3)

Screenshot aplikasi:

Tampilan awal aplikasi Gradio:

![Tampilan awal aplikasi](Screenshoot/image_1.png)

Sample `dog.jpg` setelah dimasukkan ke aplikasi:

![Input sample dog.jpg](Screenshoot/image_2.png)

Hasil deteksi pada aplikasi:

![Hasil deteksi pada aplikasi](Screenshoot/image_3.png)

Gambar output hasil anotasi:

![Output hasil deteksi dog.jpg](Screenshoot/hasil_dog.webp)

Keterbatasan proyek:

- Model hanya mengenali objek yang termasuk dalam 80 kelas MS-COCO.
- Akurasi dapat menurun jika gambar gelap, blur, objek terlalu kecil, atau objek saling menutupi.
- Proses inferensi lebih lambat jika dijalankan di CPU dibandingkan GPU.
- Hasil deteksi dipengaruhi oleh nilai confidence threshold dan NMS threshold.

## See Also

Referensi yang digunakan:

- Python Image Processing Cookbook 2020, Chapter 8: Object Detection with YOLO V3.
- Joseph Redmon dan Ali Farhadi, "YOLOv3: An Incremental Improvement", 2018.
- YOLOv3 configuration file, [https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg](https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg).
- YOLOv3 pretrained weights, [https://pjreddie.com/media/files/yolov3.weights](https://pjreddie.com/media/files/yolov3.weights).
- YOLOv3 weights mirror, [https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/download](https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/download).
- Sample image `dog.jpg`, [https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg](https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg).
- YOLO: You Only Look Once, [https://arxiv.org/abs/1506.02640](https://arxiv.org/abs/1506.02640).
- YOLO9000: Better, Faster, Stronger, [https://arxiv.org/abs/1612.08242](https://arxiv.org/abs/1612.08242).
- YOLOv3: An Incremental Improvement, [https://arxiv.org/abs/1804.02767](https://arxiv.org/abs/1804.02767).
- Darknet YOLO, [https://pjreddie.com/darknet/yolo/](https://pjreddie.com/darknet/yolo/).
- Microsoft COCO Dataset, [https://cocodataset.org](https://cocodataset.org).
- OpenCV DNN Module, [https://docs.opencv.org](https://docs.opencv.org).
- Gradio Documentation, [https://www.gradio.app/docs](https://www.gradio.app/docs).
- Hugging Face Spaces Documentation, [https://huggingface.co/docs/hub/spaces](https://huggingface.co/docs/hub/spaces).
# Lượng Tử Hóa Mô Hình cho Triển Khai trên Thiết Bị Edge

## Tổng Quan

Sau khi huấn luyện mô hình MobileNetV2 với độ chính xác đầy đủ (float32), mô hình được chuyển đổi sang định dạng TFLite đã lượng tử hóa, phù hợp để triển khai trên vi điều khiển và các thiết bị edge. Bước này rất quan trọng trong các ứng dụng IoT vì các mô hình Keras `.h5` thô quá lớn và đòi hỏi quá nhiều tài nguyên tính toán để có thể chạy trên phần cứng hạn chế như ESP32.

---

## Tại Sao Cần Lượng Tử Hóa?

Các mạng nơ-ron sau khi huấn luyện lưu trữ trọng số và giá trị kích hoạt dưới dạng số thực 32-bit (float32). Mặc dù điều này mang lại độ chính xác số học cao trong quá trình huấn luyện, nhưng lại không thực tế trên vi điều khiển vì hai lý do:

1. **Bộ nhớ**: Hầu hết các MCU chỉ có vài trăm kilobyte bộ nhớ flash và RAM. Một mô hình float32 không thể vừa với dung lượng đó.
2. **Tính toán**: Các MCU thường không có đơn vị xử lý dấu phẩy động (FPU) hoặc SIMD phần cứng, nên suy luận float32 cực kỳ chậm.

**Lượng tử hóa sau huấn luyện (Post-Training Quantization - PTQ)** giảm độ chính xác số học của cả trọng số lẫn giá trị kích hoạt — thường xuống còn số nguyên 8-bit (int8) — sau khi mô hình đã được huấn luyện xong. Kết quả là:
- Kích thước tệp mô hình nhỏ hơn (giảm khoảng 4× so với trọng số float32)
- Suy luận nhanh hơn trên phần cứng hỗ trợ số nguyên
- Tiêu thụ điện năng thấp hơn

TensorFlow Lite cung cấp hỗ trợ PTQ tích hợp thông qua `TFLiteConverter`, và tạo ra định dạng nhị phân `.tflite` giống với định dạng mà Edge Impulse xuất ra để triển khai trên MCU.

---

## Phương Pháp Lượng Tử Hóa: Lượng Tử Hóa Toàn Số Nguyên (int8)

Có hai chiến lược PTQ phổ biến trong TFLite:

| Chiến lược | Trọng số | Kích hoạt | Input/Output | Ghi chú |
|---|---|---|---|---|
| Dynamic range | int8 | float32 (lúc runtime) | float32 | Đơn giản; không cần dữ liệu hiệu chỉnh |
| **Full integer (int8)** | **int8** | **int8** | **int8** | **Cần hiệu chỉnh; phù hợp nhất cho MCU** |

Dự án này sử dụng **Lượng tử hóa toàn số nguyên (Full Integer Quantization)**, chuyển đổi cả trọng số *lẫn* giá trị kích hoạt (bao gồm cả tensor đầu vào/đầu ra của mô hình) sang int8. Đây là định dạng thân thiện nhất với MCU vì:
- Không yêu cầu bất kỳ phép tính dấu phẩy động nào trong toàn bộ quá trình suy luận.
- Mô hình đã lượng tử hóa có thể được nhúng trực tiếp dưới dạng mảng byte C (tệp `.h`) và thực thi trên firmware bare-metal (Arduino, ESP-IDF, v.v.).

Cấu hình bộ chuyển đổi trong `train_local.py` (hàm `export_tflite`, dòng 489–503):

```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset   # hiệu chỉnh
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8
tflite_model = converter.convert()
```

- `tf.lite.Optimize.DEFAULT` kích hoạt lượng tử hóa trọng số.
- `TFLITE_BUILTINS_INT8` giới hạn tất cả phép tính chỉ dùng nhân số nguyên.
- Đặt `inference_input_type` và `inference_output_type` thành `tf.int8` đảm bảo I/O của mô hình cũng là số nguyên, loại bỏ hoàn toàn việc ép kiểu float32 tại biên.

---

## Hiệu Chỉnh với Bộ Dữ Liệu Đại Diện

Lượng tử hóa toàn số nguyên cần xác định dải giá trị động của mọi tensor kích hoạt trong mạng — tức là giá trị nhỏ nhất và lớn nhất mà đầu ra của mỗi lớp có thể nhận — để tính toán đúng tham số **tỉ lệ (scale)** và **điểm không (zero-point)** cho int8. Quá trình này được thực hiện thông qua **hiệu chỉnh (calibration)** bằng **bộ dữ liệu đại diện**.

Generator `representative_dataset()` (dòng 462–487 trong `train_local.py`) đưa khoảng 100 ảnh huấn luyện thực tế, từng ảnh một, qua bộ chuyển đổi:

```python
def representative_dataset():
    num_calibration_samples = min(100, train_gen.samples)
    train_gen.reset()
    for batch_images, _ in train_gen:
        for img in batch_images:
            if samples_yielded >= num_calibration_samples:
                return
            yield [np.expand_dims(img, axis=0).astype(np.float32)]
            samples_yielded += 1
```

Mỗi mẫu là một ảnh float32 trong khoảng `[0, 1]` — cùng chuẩn hóa như lúc huấn luyện. Bộ chuyển đổi quan sát phân phối kích hoạt trên 100 mẫu và tính toán tham số lượng tử hóa cho từng tensor (scale `s`, zero-point `z`) theo công thức:

> **x_int8 = round(x_float32 / s) + z**

Việc sử dụng dữ liệu huấn luyện thực tế (thay vì nhiễu ngẫu nhiên) là quan trọng: nó đảm bảo dải hiệu chỉnh bao phủ đúng phân phối mà mô hình sẽ gặp khi suy luận thực tế.

---

## Suy Luận với Mô Hình Đã Lượng Tử Hóa

Trong quá trình suy luận, giá trị pixel thô cần được lượng tử hóa lại từ float32 sang int8 trước khi đưa vào mô hình. Script `evaluate_tflite.py` xử lý điều này tự động bằng cách đọc tham số lượng tử hóa từ metadata tensor đầu vào của mô hình (dòng 59–76):

```python
in_scale, in_zero = input_details[0]["quantization"]
img_q = np.round(img / in_scale + in_zero).clip(-128, 127).astype(np.int8)
interpreter.set_tensor(input_details[0]["index"], img_q[np.newaxis])
```

Tương tự, logit int8 đầu ra được giải lượng tử hóa trở lại thành xác suất float32 trước khi áp dụng `argmax`:

```python
out_scale, out_zero = output_details[0]["quantization"]
out_float = (out_int8.astype(np.float32) - out_zero) * out_scale
```

---

## Xuất Ra C Header để Nhúng vào Firmware MCU

Sau khi tạo ra tệp nhị phân `.tflite`, script `export_header.py` (và cả hàm `export_tflite` trong `train_local.py`) tuần tự hóa toàn bộ mô hình thành mảng `unsigned char` trong C:

```c
const unsigned char model[] = {
  0x1c, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, ...
};
const unsigned int model_len = 634675;
```

Tệp `.h` này được `#include` trực tiếp vào firmware MCU (Arduino sketch, ESP-IDF component, v.v.) và truyền vào `tflite::MicroInterpreter`. Không cần hệ thống tệp hay thẻ SD — mô hình nằm hoàn toàn trong bộ nhớ flash của MCU.

---

## Kết Quả

### Kích Thước Mô Hình

| Định dạng | Kích thước | Ghi chú |
|---|---|---|
| Keras `.h5` (float32) | 4.8 MB | Sản phẩm huấn luyện; không thể triển khai trên MCU |
| TFLite int8 (đã lượng tử hóa) | **619.8 KB** | Giảm ~7.9×; vừa với flash ESP32 |

Mức giảm 7.9× đến từ hai hiệu ứng: (1) trọng số nén từ float32 (4 byte) xuống int8 (1 byte), và (2) định dạng flat-buffer của TFLite gọn hơn so với HDF5.

### Độ Chính Xác

| Mô hình | Độ chính xác trên tập test |
|---|---|
| Float32 Keras (baseline) | **89.40%** |
| TFLite int8 (đã lượng tử hóa) | **79.00%** |
| **Chênh lệch** | **−10.40 pp** |

### So Sánh F1-Score Theo Từng Lớp

| Lớp | Float32 F1 | TFLite int8 F1 | Δ F1 |
|---|---|---|---|
| battery | 0.8989 | 0.8347 | −0.064 |
| biological | 0.9231 | 0.8842 | −0.039 |
| cardboard | 0.8802 | 0.7511 | −0.129 |
| metal | 0.8659 | 0.7775 | −0.088 |
| paper | 0.9056 | 0.7028 | −0.203 |

**cardboard** và **paper** chịu mức giảm lớn nhất sau lượng tử hóa. Hai lớp này có đặc điểm hình ảnh tương đồng (bề mặt phẳng, màu sáng với các hoa văn in ấn), khiến chúng khó phân biệt hơn khi các giá trị kích hoạt chi tiết bị làm tròn xuống 8-bit.

---

## Thảo Luận: Tại Sao Mức Giảm Độ Chính Xác Lại Lớn Hơn Dự Kiến?

Mức giảm 10.4 pp lớn hơn mức thường gặp (1–3 pp trên các benchmark tiêu chuẩn). Có ba yếu tố đóng góp chính:

1. **Backbone gọn (alpha = 0.35)**: Hệ số nhân chiều rộng của MobileNetV2 được đặt là 0.35 để vừa với ESP32. Với ít bộ lọc hơn trên mỗi lớp, mỗi trọng số đơn lẻ mang nhiều thông tin hơn theo tỉ lệ, nên lỗi làm tròn int8 có tác động lớn hơn đến kết quả.

2. **Bộ dữ liệu hiệu chỉnh nhỏ (100 ảnh)**: Chỉ sử dụng 100 mẫu để hiệu chỉnh. Một bộ dữ liệu lớn hơn và cân bằng giữa các lớp (500–1000 ảnh) sẽ tạo ra ước lượng dải kích hoạt chính xác hơn.

3. **Phân bố hiệu chỉnh không đều**: Nếu 100 ảnh hiệu chỉnh không được lấy đều từ tất cả 5 lớp, dải kích hoạt của một số lớp có thể bị ước lượng sai, gây hiện tượng cắt cụt (clipping) khi suy luận.

**Các cải tiến có thể thực hiện**:
- Tăng số mẫu hiệu chỉnh lên 500+ với phân bố đều giữa các lớp.
- Sử dụng **Huấn luyện nhận thức lượng tử hóa (Quantization-Aware Training - QAT)**, mô phỏng việc làm tròn int8 *trong quá trình huấn luyện* để mô hình học cách bù trừ sai số — thường thu hẹp khoảng cách xuống dưới 1 pp.
- Thử dynamic-range quantization như một sự đánh đổi: mô hình nhỉnh hơn một chút nhưng thường cho độ chính xác cao hơn.

---

## Tóm Tắt

| Bước | Công cụ / Phương pháp | Đầu ra |
|---|---|---|
| Lượng tử hóa sau huấn luyện | `TFLiteConverter` với full int8 | `model_local.tflite` (620 KB) |
| Hiệu chỉnh | 100 ảnh huấn luyện đại diện | Scale & zero-point cho từng tensor |
| Xuất C header | `export_header.py` | `model_local.h` (nhúng được vào firmware) |
| Đánh giá mô hình lượng tử hóa | `evaluate_tflite.py` + `tf.lite.Interpreter` | Độ chính xác 79.00%, confusion matrix |

Mô hình đã lượng tử hóa đủ nhỏ để vừa với 4 MB flash của ESP32 cùng với firmware, và không yêu cầu bất kỳ phép tính dấu phẩy động nào, giúp việc phân loại rác theo thời gian thực trực tiếp trên thiết bị trở nên khả thi.

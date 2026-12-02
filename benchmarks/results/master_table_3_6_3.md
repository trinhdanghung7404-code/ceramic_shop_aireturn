### BẢNG 3.6.3: BẢNG SO SÁNH ĐA MÔ HÌNH IN NGANG KHỔ LỚN (ĐỒ ÁN TỐT NGHIỆP)

| STT | Mô hình (Model Name) | Không gian đặc trưng | Kiến trúc phân loại | Số layer train | Số tham số học | Accuracy (D1) | Accuracy (D2->D5) | Macro F1 | FAR (D2 Glare) | Độ trễ suy luận | Bộ nhớ trọng số |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | **Heuristic CIELAB (Baseline)** | L*a*b* (Delta E) | Ngưỡng cắt cứng (>25.0) | 0 | 0 | 54.6% | 40.1% | 0.2956 | 73.9% | 0.24 ms | 0 KB |
| **M2** | **ResNet-50 + Head** | CNN Map (2048-d) | Linear(2048 -> 4) | 1 | 8,196 | 75.0% | 43.3% | 0.4844 | 91.4% | 0.31 ms | ~97.8 MB |
| **M3** | **CLIP (ViT-B/16)** | Visual Token (512-d) | Linear(512 -> 4) | 1 | 2,052 | 75.3% | 36.7% | 0.3715 | 100.0% | 451.03 ms | ~340 MB |
| **M4** | **DINOv2 Cosine thuần** | Patch Tokens (384-d) | Khoảng cách Cosine | 0 | 0 | 64.9% | 51.3% | 0.3921 | 84.4% | 0.09 ms | ~84.2 MB |
| **M5** | **DINOv2 + CD-MLP (Đề xuất)** | Vi sai Delta f (384-d) | Bottleneck MLP 3-tầng | 3 | 53,860 | 80.9% | 56.3% | 0.5917 | 28.7% | 0.41 ms | ~0.21 MB |

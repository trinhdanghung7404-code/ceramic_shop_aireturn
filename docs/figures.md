# Quy ước hình / Figure conventions (Đề xuất cho Chương 3 — sinh viên xác nhận)

Quy ước chung cho các hình trong Chương 3. Sinh viên quyết định; muốn đổi thì sửa ở đây trước, rồi mới vẽ lại.

| Mục / Item | Quy ước / Convention |
|---|---|
| Công cụ cho từng loại hình / Tool for each kind of figure | `matplotlib` (300 DPI) cho sơ đồ khối và biểu đồ cột; ảnh kết xuất trực tiếp từ `ReferencePipeline` cho ảnh minh họa thực tế |
| Tệp kiểu dùng chung / Shared style file | `docs/figures/src/generate_chapter3_figures.py` |
| Phông, cỡ chữ khi in / Font, printed text size | `DejaVu Sans`, cỡ chữ in từ `8,5 pt` đến `9,2 pt` (không nhỏ hơn `8,0 pt`) |
| Độ rộng khi in / Printed widths | `15,0 cm`–`15,5 cm` (nằm gọn trong bề rộng vùng chữ `16,0 cm` của trang A4 lề PTIT) |
| Màu và nghĩa của từng màu / Each color and its meaning | Xanh lam nhạt (`#EAF1F8` / `#DFECF7`): xử lý chính; Cam nhạt (`#FDF3E7`): cổng lọc bảo vệ biên; Xanh lá nhạt (`#E8F4EA`): đầu ra/kết luận; biểu đồ cột kết hợp màu và nét gạch (`hatch`) để đọc rõ khi in đen trắng |
| Ký hiệu / Notation | Hộp bo góc + mũi tên một chiều cho luồng xử lý; dấu phẩy thập phân tiếng Việt trên nhãn biểu đồ |
| Tên loại hình trong chú thích / Name of each kind in captions | `Hình 3.x:` đặt bên dưới hình, chữ nghiêng `Times New Roman 12 pt`, căn giữa |
| Nơi để mã nguồn hình, lệnh dựng lại / Where sources live, rebuild command | `docs/figures/src/generate_chapter3_figures.py` — lệnh dựng lại: `python docs/figures/src/generate_chapter3_figures.py`; dựng Word: `python docs/figures/src/build_chuong_3_docx.py` |
| Nguồn các hình tĩnh kế thừa / Static inherited figures | `docs/figures/benchmark_scenarios_showcase.png` (Hình 3.2: ảnh minh họa tập đối chuẩn D1–D5 sinh bởi `training/generate_benchmark_scenarios.py`) và `docs/figures/cross_view_dedup_proof.png` (Hình 3.6: ảnh kết xuất kiểm chứng khử trùng lặp đa góc 3D từ `docs/figures/`) |

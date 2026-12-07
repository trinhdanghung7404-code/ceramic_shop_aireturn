# Thuật ngữ / Terms

Mỗi khái niệm một cách gọi, dùng thống nhất trong văn bản, bảng và nhãn hình. Thêm dòng khi đặt tên cho một khái niệm mới; sinh viên quyết định tên dùng.
One name per concept, used the same way in the text, tables and figure labels. Add a row when a new concept is named; the student decides which name to use.

| Dùng / Use | Không dùng / Avoid | Nghĩa, ghi chú / Meaning, note |
|---|---|---|
| Module Đổi trả | phân hệ hoàn hàng, module AI return | Tên thống nhất của phân hệ kiểm định bình gốm hoàn trả |
| Hồ sơ vân tay chuẩn (`.pt`) | profile mẫu, file vân tay | Tệp lưu ảnh chuẩn và đặc trưng DINOv2 của từng mã bình/góc chụp |
| Đường bao silhouette | viền bóng, đường viền ảnh, mask nền | Đường biên nhị phân thân bình thu được sau bước tách nền `u2netp` |
| Cổng kiểm chứng không gian song ánh (`SpatialPairwiseVerifier`) | bộ lọc DINOv2, mạng so khớp cặp | Mô-đun đánh giá tương đồng đối ứng 2 chiều trên lưới 16×16 DINOv2 |
| Cổng lọc viền bóng silhouette (`Silhouette-Rim Halo Invariant Gate`) | bộ lọc halo, lọc viền rembg | Cơ chế 2 điểm chốt chặn mầm và bước leo dọc mép ngoài tách nền |
| Mạng phân loại `CD-MLP` | MLP head, bộ phân loại lỗi | Mạng nơ-ron 53.860 tham số phân loại 4 nhóm khuyết tật gốm sứ |
| Khử trùng lặp đa góc 3D | gộp lỗi đa góc, 3D dedup | Thuật toán hợp nhất lỗi giáp ranh giữa các cặp góc nhìn liền kề |
| Cảnh báo giả (`FP`) / Tỷ lệ báo động giả (`FAR`) | báo nhầm, dương tính giả không thống nhất | False Positive / False Alarm Rate |

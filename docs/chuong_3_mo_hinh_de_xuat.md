# CHƯƠNG 3: PHÁT HIỆN VÀ THẨM ĐỊNH KHUYẾT TẬT ĐA GÓC 3D CHO MODULE ĐỔI TRẢ

Chương này trình bày trọn vẹn phương pháp kỹ thuật và kết quả thực nghiệm của **Module Đổi trả** — phân hệ chịu trách nhiệm thẩm định tự động tình trạng nguyên vẹn của sản phẩm gốm sứ khi khách hàng gửi yêu cầu hoàn trả qua ứng dụng Web di động. Nội dung chương đi theo đúng luồng xử lý thực tế của hệ thống: từ thu thập ảnh mẫu chuẩn và dẫn hướng chụp trên di động, tiền xử lý chuẩn hóa, mô hình hóa hình học 3D và bộ sinh dữ liệu thử thách, chuẩn hóa ánh sáng kết hợp căn chỉnh hình học 2 tầng, phát hiện đa luồng và kiểm chứng không gian bằng `DINOv2`, hoàn thiện vùng lỗi trên không gian vị trí–hướng $SE(2)$, khử trùng lặp đa góc 3D, cho tới đối chuẩn mô hình và đánh giá định lượng trên cả tập dữ liệu thử thách lẫn các phiên chụp thực tế.

---

## 3.1. Tổng quan Module Đổi trả và Kiến trúc Hệ thống 5 Tầng

### 3.1.1. Phát biểu bài toán và các thách thức thực tế

Trong quy trình đổi trả hàng thương mại điện tử đối với sản phẩm gốm sứ thủ công (gốm Bát Tràng), bài toán thẩm định tự động được phát biểu như sau:

- **Đầu vào (Input):** Tập 4 ảnh chụp thực tế từ camera điện thoại của khách hàng ứng với 4 góc nhìn trực giao quanh trục đối xứng đứng của bình gốm:
  $$\Omega_{\text{views}} = \{\text{front}\ (0^\circ),\ \text{back}\ (180^\circ),\ \text{left}\ (90^\circ),\ \text{right}\ (270^\circ)\}$$
  đi kèm bộ hồ sơ mẫu chuẩn xuất kho (`*_profile.pt`) được đăng ký sẵn cho đúng mã sản phẩm (**20 mã bình gốm** từ `B1` đến `B22`).
- **Đầu ra (Output):** Tập khuyết tật duy nhất ở cấp độ thực thể 3D sau khi loại bỏ trùng lặp giữa các góc nhìn liền kề, bao gồm loại lỗi (`crack`, `chip`, `stain`, `thread`, `ribbon`), đường bao contour/bounding box trên khung chuẩn `1024×1024`, tỷ lệ diện tích tổn hại và phán quyết tổng thể của phiên (`INTACT`, `DEFECTIVE`, `SEVERE_DAMAGE`, hoặc `NEEDS_REVIEW`).

Khác với bài toán kiểm lỗi công nghiệp trong buồng chụp cố định, việc thẩm định ảnh gốm sứ chụp bằng điện thoại tại nhà khách hàng phải xử lý đồng thời **4 thách thức chính**:

1. **Khác biệt camera và phản xạ lóa trên men bóng:** Các dòng điện thoại khác nhau cho tông màu và độ sáng không đồng nhất; điều kiện thiếu sáng gây nhiễu hạt, còn lớp men gốm thủy tinh bóng dễ phản xạ ánh đèn tạo ra các đốm lóa chói gần giống khuyết tật.
2. **Sai lệch góc chụp và phông nền phức tạp:** Người dùng cầm tay chụp thường bị nghiêng lệch góc khoảng $5^\circ$–$15^\circ$, sai khác khoảng cách so với ảnh mẫu tại kho, đồng thời lẫn nhiều vật thể xung quanh (mặt bàn, nền gạch, chân đế gỗ).
3. **Hoa văn vẽ tay nghệ nhân phức tạp:** Các họa tiết thủ công (hoa sen, cánh buồm, chữ thư pháp) có mật độ nét vẽ và độ tương phản rất cao, dễ gây nhầm lẫn với vết nứt cơ học hoặc che khuất khuyết tật thật khi nằm chồng lên nhau.
4. **Đứt đoạn cục bộ và đếm trùng lặp đa góc 3D:** Các lỗi dạng mảnh dài (vết nứt, sợi dây tối màu, dải băng) dễ bị đứt khúc hoặc mất tín hiệu khi cắt qua vùng hoa văn đậm; đồng thời một vết lỗi nằm ở vùng giáp ranh giữa hai mặt kề nhau sẽ xuất hiện ở cả hai bức ảnh, gây đếm thừa nếu không khử trùng lặp 3D.

### 3.1.2. Kiến trúc tổng thể 5 tầng của hệ thống (`ReferencePipeline`)

Để giải quyết đồng thời 4 thách thức trên mà vẫn giữ cân bằng giữa khả năng bắt đủ lỗi và hạn chế báo động giả, hệ thống được tổ chức thành **kiến trúc lai 5 tầng xử lý tuần tự – bổ trợ** (`ReferencePipeline`):

- **Tầng 1 — Thu thập dẫn hướng và Tiền xử lý chuẩn hóa:** Hỗ trợ khách hàng căn góc chụp bằng lớp phủ bóng mờ `Ghost Overlay` và tự động chụp khi khung hình ổn định; tách nền đối tượng bằng mô hình phân đoạn, chuẩn hóa về khung `1024×1024` nền trắng thuần và tạo các mặt nạ loại trừ vùng cháy sáng/lóa (`ignore_mask`) và chân đế gỗ (`is_stand`).
- **Tầng 2 — Chuẩn hóa ánh sáng, Căn chỉnh hình học 2 tầng và Lọc lóa:** Cân bằng ánh sáng – màu đèn bằng `Log-Retinex`; căn chỉnh toàn cục phân cấp `SIFT + RANSAC` (có dự phòng theo đường viền `Silhouette Fallback`), căn chỉnh tinh mặt cong 3D bằng dòng quang `Farneback Optical Flow`, và lọc bỏ đốm lóa phản xạ gương qua hệ thống cửa lọc vật lý 3 lớp.
- **Tầng 3 — Đề xuất ứng viên đa luồng và Kiểm chứng không gian `DINOv2`:** Kết hợp 6 nhóm luồng đề xuất ứng viên bổ trợ (màu sắc ngoại lai, sai phân căn chỉnh, khuyết biên, nứt/rỗ men, nổi bật đa thang độ và bất tương đồng `DINOv2`), phân loại qua mạng `CeramicDefectHead (CD-MLP)` và kiểm chứng không gian bằng `SpatialPairwiseVerifier` có cơ chế 2 chế độ ngưỡng (`Dual-Regime`) thích nghi giữa ảnh chuẩn và ảnh chụp điện thoại.
- **Tầng 4 — Hoàn thiện vùng lỗi (`Support Completion`) và Khôi phục trên $SE(2)$:** Nối liền và mở rộng đủ chiều dài cho các vùng lỗi bị đứt đoạn qua 3 trụ cột (`Pillar 1A` lan truyền sắc độ trắc địa, `Pillar 2B` dò mầm tuyến tính toàn cục không cần seed, `Pillar 1B` đường cong Elastica trên không gian vị trí–hướng $SE(2)$), sau đó hợp nhất mảnh và khử trùng lặp chéo lớp theo khoảng cách đường bao thực.
- **Tầng 5 — Khử trùng lặp đa góc 3D và Tổng hợp phán quyết:** Chiếu tọa độ chuẩn hóa giữa các cặp góc nhìn liền kề, đối chiếu ràng buộc biên – cao độ – tương thích loại lỗi và hàm chi phí tổng hợp (`Composite Cost`) để gộp các phát hiện trùng lặp, xuất ảnh đối chiếu 3 khung hình và kết luận phiên kiểm định.

```mermaid
flowchart TD
    IN["Đầu vào: 4 ảnh điện thoại (front, back, left, right) + Hồ sơ mẫu chuẩn"]
    T1["Tầng 1: Dẫn hướng chụp Ghost Overlay & Tiền xử lý chuẩn hóa 1024x1024"]
    T2["Tầng 2: Cân bằng sáng Log-Retinex + Căn chỉnh 2 tầng (SIFT -> Optical Flow) + Lọc lóa"]
    T3["Tầng 3: Đề xuất đa luồng + DINOv2 + CD-MLP + SpatialPairwiseVerifier (Dual-Regime)"]
    T4["Tầng 4: Hoàn thiện vùng lỗi & SE(2) (Pillar 1A -> 2B -> 1B) + Hợp nhất theo đường bao"]
    T5["Tầng 5: Khử trùng lặp đa góc 3D (Composite Cost) & Tổng hợp phán quyết"]
    OUT["Đầu ra: Tập khuyết tật 3D duy nhất, ảnh 3 khung hình & Kết luận phiên"]

    IN --> T1 --> T2 --> T3 --> T4 --> T5 --> OUT
```

*Hình 3.1: Kiến trúc tổng thể 5 tầng của hệ thống thẩm định khuyết tật gốm sứ đa góc 3D (`ReferencePipeline`).*

---

## 3.2. Thu thập Dữ liệu Mẫu chuẩn, Dẫn hướng Chụp Di động và Tiền xử lý Chuẩn hóa

### 3.2.1. Đăng ký hồ sơ mẫu chuẩn xuất kho (`Master Reference Enrollment`)

Thay vì cố gắng nhận diện khuyết tật mù trên ảnh đơn lẻ (rất dễ nhầm nét vẽ hoa văn thủ công với vết nứt), hệ thống áp dụng chiến lược đối chứng với ảnh mẫu xuất kho của đúng mã sản phẩm. Kho dữ liệu chuẩn được xây dựng cho **20 mã bình gốm Bát Tràng thực tế** (`B1–B15, B17, B19–B22`), mỗi mã chụp cố định tại 4 góc trực giao cách đều $90^\circ$ (`front`, `back`, `left`, `right`), tổng cộng **80 góc chuẩn**.

Ảnh mẫu sau khi tách nền trong suốt (`RGBA`) được lưu trữ đồng thời ở hai dạng phục vụ hai khâu khác nhau:

1. **Ảnh bóng mờ dẫn hướng (`data/ghost_overlays/`):** Lưu ảnh tách nền 4 góc để hiển thị trực tiếp lớp phủ định vị trên giao diện camera di động.
2. **Hồ sơ đặc trưng tiền tính toán (`data/profiles/{product_id}_profile.pt`):** Được tạo sẵn một lần khi nhập mẫu mới vào kho (`enroll_product`) để tái sử dụng nhanh khi kiểm định. Mỗi hồ sơ gồm:
   - Ảnh tham chiếu đã đặt trên nền trắng thuần (`reference_bgr`) và kích thước chuẩn.
   - Mặt nạ thân bình (`fg_mask`) và mặt nạ vùng lõi nội thất thu hẹp (`inner_mask`) để thống kê màu nền không bị nhiễu bởi đường viền ngoài.
   - Bản đồ đặc trưng `DINOv2` trích xuất sẵn ở độ phân giải `448×448` (`dino_features`) giúp giảm thời gian tính toán khi khách gửi ảnh hoàn trả.
   - Bản đồ dung sai biên hoa văn (`edge_tolerance_map`) và các đặc trưng sắc độ nền gốc trong không gian `CIE Lab`.

### 3.2.2. Dẫn hướng thị giác và tự động chụp ổn định trên Web di động

Để giảm thiểu sai lệch góc nhìn, tỷ lệ và độ rung nhòe ngay từ khâu người dùng cầm điện thoại chụp ảnh, giao diện Web di động (`templates/capture.html`) tích hợp 3 cơ chế hỗ trợ trực tiếp trên trình duyệt:

1. **Lớp phủ bóng mờ (`Ghost Overlay`) và tự căn khớp (`Auto-Snap`):** Màn hình camera hiển thị đường bóng bán trong suốt của đúng góc đang chụp với độ mờ mặc định **40%**, kèm thanh trượt để khách hàng tự điều chỉnh theo ánh sáng phòng. Hệ thống đồng thời so khớp nhanh khung hình camera với mẫu bóng mờ trên lưới thu nhỏ (cho phép dịch chuyển căn chỉnh nhẹ quanh tâm khung) nhằm nhắc người dùng đưa thân bình vào đúng vị trí.
2. **Phát hiện ổn định khung hình thích nghi ánh sáng (`calcMotion`):** Thay vì dựa vào cảm biến con quay hồi chuyển vốn không đồng nhất giữa các điện thoại và trình duyệt, giao diện đo trực tiếp mức độ thay đổi điểm ảnh ở vùng trung tâm giữa hai khung hình liên tiếp. Trước khi tính sai phân, thuật toán trừ đi độ dịch chuyển độ sáng trung bình toàn khung (`meanShift`) để tránh bị nhiễu khi camera tự bù sáng hoặc đèn huỳnh quang nhấp nháy. Khi khung hình giữ yên ổn định trong khoảng thời gian cấu hình, hệ thống tự động kích hoạt chụp, hạn chế rung tay do thao tác chạm màn hình.
3. **Cảnh báo chống chụp trùng góc:** Sau mỗi góc chụp, hệ thống so sánh độ tương đồng điểm ảnh chuẩn hóa giữa ảnh mới với các góc đã chụp trước đó; nếu ảnh gần như giống hệt góc cũ, giao diện sẽ cảnh báo để khách xoay bình sang đúng mặt tiếp theo.

### 3.2.3. Tách nền, chuẩn hóa khung `1024×1024` và mặt nạ loại trừ quang học – chân đế

Khi ảnh chụp từ điện thoại gửi về máy chủ, bộ tiền xử lý (`core/preprocessor.py`) và tầng khởi tạo kiểm định (`core/pipeline.py`) đưa ảnh về trạng thái đồng nhất qua 3 bước:

1. **Tách nền đối tượng và chuẩn hóa khung `1024×1024` nền trắng thuần (`clean_rembg_image`):**
   - Với ảnh đã có sẵn kênh trong suốt `RGBA` (như ảnh mẫu chuẩn), hệ thống trộn alpha trực tiếp lên nền trắng thuần `(255, 255, 255)` mà không cần chạy lại mô hình tách nền.
   - Với ảnh màu chụp từ điện thoại, hệ thống thu gọn an toàn nếu ảnh quá lớn rồi tách nền bằng mô hình `u2netp` / `rembg` (chạy trên ONNX Runtime).
   - Cả ảnh màu và mặt nạ đối tượng được cắt gọn sát theo khung bao thân bình, thu phóng giữ nguyên tỷ lệ và đặt chính giữa khung chuẩn **`1024×1024` nền trắng thuần** có chừa lề an toàn xung quanh. Việc dùng nền trắng thuần giúp hạn chế hiện tượng rò rỉ viền tối dọc mép bình gốm sáng màu.
2. **Xây dựng mặt nạ loại trừ quang học (`ignore_mask`):**
   Để ngăn các vùng chói đèn hoặc mất thông tin cảm biến gây báo động giả ở bước so sánh sai phân, hệ thống kết hợp hai mặt nạ trên vùng nội thất thân bình:
   - *Mặt nạ phản xạ gương 2 tầng (`detect_specular_mask`):* Trong không gian `HSV`, tìm các lõi chói rất sáng, độ bão hòa màu rất thấp và sáng nổi bật hơn hẳn vùng nền lân cận, sau đó chỉ cho phép mở rộng sang vùng lóa mềm ngay sát lõi để tránh ăn lan vào men trắng lành.
   - *Mặt nạ bão hòa cực trị (`detect_saturated_mask`):* Trong không gian `CIE Lab`, đánh dấu các điểm ảnh bị cháy trắng tuyệt đối hoặc bệt đen tuyệt đối — những vùng đã mất thông tin bề mặt và không thể phục hồi.
   - Hai mặt nạ được gộp thành `ignore_mask`. Nếu diện tích bị che lấp chiếm tỷ lệ quá lớn trên thân bình, hệ thống gắn cờ cảnh báo yêu cầu khách chụp lại (`should_reshoot`).
3. **Loại trừ chân đế gỗ thích nghi theo chiều cao bình (`is_stand`):**
   Khi chụp tại nhà, bình gốm thường đặt trên đế gỗ tối màu có hình dáng thay đổi so với ảnh kho. Dựa theo tỷ lệ chiều cao chuẩn hóa dọc thân bình mẫu, hệ thống tự động nhận diện vùng tối bất thường nằm ở phần đáy (nơi bình mẫu vốn là men sáng) và loại trừ khỏi mặt nạ kiểm định hợp lệ (`valid_inspect_mask`) cùng rìa tiếp xúc sát đáy, giúp tránh báo lỗi giả do đế gỗ và bóng đổ dưới chân bình.

```mermaid
flowchart TD
    CAP["1. Web di động: Ghost Overlay 40%, Auto-Snap và ổn định khung hình"]
    DUP["2. Kiểm tra chống chụp trùng góc nhìn"]
    SEG["3. Tách nền u2netp/rembg (ONNX) hoặc dùng sẵn kênh Alpha RGBA"]
    STD["4. Cắt sát thân bình và chuẩn hóa khung 1024x1024 nền trắng có đệm lề"]
    IGN["5a. Mặt nạ quang học ignore_mask (vùng lóa gương HSV + vùng cháy sáng/bệt đen Lab)"]
    EX["5b. Loại trừ chân đế gỗ is_stand và rìa đáy theo chiều cao chuẩn hóa"]
    OUT["6. Đầu ra Tầng 1: Ảnh chuẩn hóa 1024x1024 và valid_inspect_mask sang Tầng 2"]

    CAP --> DUP --> SEG --> STD
    STD --> IGN --> OUT
    STD --> EX --> OUT
```

*Hình 3.2: Quy trình dẫn hướng thu thập ảnh di động, tách nền chuẩn hóa `1024×1024` và xây dựng mặt nạ loại trừ quang học – chân đế.*

---

## 3.3. Mô hình Hình học 3D và Bộ sinh Dữ liệu Khuyết tật Vật lý

Trong bài toán kiểm định gốm sứ, việc cố tình làm vỡ nhiều sản phẩm thật để lấy mẫu huấn luyện là quá tốn kém. Do đó, hệ thống xây dựng bộ sinh khuyết tật tổng hợp dựa trên hình học bề mặt 3D và đặc trưng quang học vật lý (`training/dataset_generator.py`, `training/generate_benchmark_scenarios.py`), phục vụ huấn luyện các tầng nơ-ron và tạo bộ kiểm thử đa kịch bản có nhãn tọa độ chính xác.

### 3.3.1. Mô hình bề mặt trụ tròn xoay (`Vase3DSurfaceModel`)

Bình gốm Bát Tràng có dạng đối xứng tròn xoay quanh trục đứng $Y$. Sau khi loại bỏ phần đáy tiếp xúc chân đế trên mặt nạ đối tượng và ước lượng tỷ lệ quy đổi kích thước thực theo chiều cao bình chuẩn (`350 mm`), mô hình bề mặt 3D được xây dựng qua 3 bước:

1. **Trích xuất trục đối xứng và bán kính thiết diện:** Tại mỗi dòng quét cao độ $y$ với hai điểm biên trái $x_L(y)$ và biên phải $x_R(y)$ của thân bình, tọa độ tâm trục và bán kính quan sát được tính bằng:
   $$x_c(y) = \frac{x_L(y) + x_R(y)}{2}, \qquad R(y) = \frac{x_R(y) - x_L(y)}{2}$$
2. **Làm mịn đường bao đệm biên 1D (`Edge-Padding 1D Convolution`):** Nếu làm mịn đường bao $R(y)$ bằng tích chập chuẩn có đệm số `0` ở hai đầu, bán kính tại miệng bình và đáy bình sẽ bị kéo tụt mạnh. Thuật toán khắc phục bằng cách đệm lặp giá trị biên ở hai đầu trước khi lấy trung bình trượt:
   $$\tilde{R}(y) = \frac{1}{K} \sum_{k=-p}^{p} R_{\text{pad}}(y + k), \qquad \tilde{x}_c(y) = \frac{1}{K} \sum_{k=-p}^{p} x_{c,\text{pad}}(y + k)$$
   (với cửa sổ làm mịn nhỏ $K = 2p + 1$). Nhờ đó, đường sinh dọc thân bình được làm mượt nhưng vẫn bảo toàn đúng bán kính ở sát miệng và chân đế.
3. **Phép chiếu bề mặt cong 3D và hiệu ứng co ngắn phối cảnh ($\cos\theta$):** Một điểm bề mặt tại góc phương vị $\theta \in (-\frac{\pi}{2}, \frac{\pi}{2})$ và cao độ $y$ được chiếu lên mặt phẳng ảnh 2D cùng hiệu ứng co ngắn bề rộng quan sát (`Foreshortening`):
   $$x_{2D}(\theta, y) = \tilde{x}_c(y) + \tilde{R}(y)\sin\theta, \qquad \Delta x_{2D} = \Delta s_{3D}\cos\theta(x, y)$$
   Nhờ hệ số $\cos\theta$, mọi vết nứt, sứt mẻ hay vết ố khi tiến dần ra hai mép ngoài thân bình đều tự động uốn cong và thu hẹp bề rộng giống như quan sát trên vật thể 3D thật.

### 3.3.2. Bộ sinh 3 nhóm khuyết tật vật lý và gán nhãn tự động (`Zero-Manual Labeling`)

Trên nền bề mặt `Vase3DSurfaceModel`, thuật toán tổng hợp 3 nhóm khuyết tật vật lý bám sát tính chất vật liệu gốm sứ:

1. **Nhóm 1 — Nứt vỡ kết cấu (`Crack`):**
   - *Nứt rạn tóc men vi mô:* Mô phỏng bằng đường đi ngẫu nhiên (Random Walk) bám theo độ cong 3D, có hiệu ứng nổi quang học hai mép rãnh (mép sáng phản quang và mép bóng đổ theo hướng chiếu sáng) thay vì vẽ nét đen phẳng.
   - *Nứt toác miệng bình:* Khe nứt xuất phát từ vành miệng xé dọc xuống cổ bình, có phân nhánh tự nhiên, lòng khe tối hấp thụ ánh sáng và có vết men dập trắng ngà ở điểm va chạm đầu tiên.
   - *Nứt toác thân bình xé hoa văn:* Vết nứt xuyên ngang thân bình cắt đứt các nét hoa văn màu lam, tạo độ gián đoạn cấu trúc mạnh.
2. **Nhóm 2 — Sứt mẻ cơ học (`Chip`):**
   - *Mẻ khuyết biên vành miệng / chân đế:* Cắt khuyết trực tiếp vào đường bao silhouette và khoét rỗng kênh Alpha tại phần gốm bị vỡ mất, để lộ gờ gãy dạng sóng sò, bóng đổ lòng mẻ và viền men vỡ trắng ngà.
   - *Bóc vảy men thân bình:* Mô phỏng lực va đập làm bong mảng men bóng bên ngoài, để lộ lớp cốt đất nung lõm nhẹ uốn cong theo phép chiếu 3D.
3. **Nhóm 3 — Sai lệch màu sắc bề mặt (`Stain`):**
   - *Vết ố trà / cà phê hữu cơ:* Tông nâu hổ phách mô phỏng hiệu ứng vành cà phê (viền ngoài lắng đọng đậm màu, vùng tâm loãng bán trong suốt).
   - *Vết mực bút dạ kiểm kho:* Nét mực bán trong suốt tông xanh dương hoặc đỏ, mô phỏng vết đánh dấu trong quá trình vận chuyển/kiểm kho.
   - *Vết quẹt ma sát:* Vệt sọc xám tro bám trên bề mặt men.

**Cơ chế gán nhãn tự động (`Zero-Manual Labeling`):** Ngay lúc sinh từng vết lỗi, hệ thống tự động tính khung bao nhỏ nhất `[x, y, w, h]` từ mặt nạ lỗi và ghi đồng bộ vào tệp cấu trúc `ground_truth_*.json` kèm mã bình, góc chụp và loại lỗi. Cách làm này giúp tạo hàng nghìn mẫu huấn luyện và kiểm thử có nhãn chuẩn từng pixel mà không cần vẽ tay thủ công.

### 3.3.3. Thiết kế 5 kịch bản thử thách quang học – hình học (`D1 → D5`)

Từ tập dữ liệu khuyết tật 3D tổng hợp, hệ thống xây dựng 5 kịch bản thử thách (`generate_benchmark_scenarios.py`) nhằm đánh giá riêng rẽ khả năng chịu lỗi của mô hình trước từng nhóm điều kiện bất lợi thực tế (Bảng 3.1).

*Bảng 3.1: Tổng hợp 5 kịch bản thử thách quang học – hình học dùng cho đối chuẩn và kiểm định.*

| Kịch bản | Tên kịch bản | Cơ chế tạo nhiễu | Mục tiêu kiểm định |
| --- | --- | --- | --- |
| **`D1`** | Điều kiện chuẩn (`D1_Standard`) | Ảnh gốc tách nền sạch, đủ sáng, chính diện | Thiết lập mốc hiệu năng cơ sở (Accuracy, Macro F1, Box-IoU) |
| **`D2`** | Lóa sáng men bóng (`D2_Specular_Glare`) | Bơm 1–2 đốm lóa elip suy giảm Gaussian tạo vùng phản xạ chói mạnh trên thân bình | Kiểm định khả năng chống báo động giả (`FAR`) của cửa lọc lóa và bộ phân loại |
| **`D3`** | Biến thiên ánh sáng (`D3_Illumination`) | Thay đổi độ sáng bằng biến đổi Gamma (thiếu sáng hoặc quá sáng) kèm lệch nhiệt độ màu | Kiểm định tính ổn định quang trắc của `Log-Retinex` và đặc trưng `DINOv2` |
| **`D4`** | Nghiêng góc & Rung lắc (`D4_Perspective_Tilt`) | Áp dụng biến đổi phối cảnh `Homography` (xoay nhẹ khoảng $\pm 7.5^\circ$, co dãn tỷ lệ, dịch chuyển và cắt xiên) đồng thời biến đổi tương ứng nhãn bbox | Kiểm định hiệu quả căn chỉnh 2 tầng (`SIFT + Optical Flow`) và cơ chế `Dual-Regime` |
| **`D5`** | Hoa văn phức tạp (`D5_Intricate_Artistry`) | Đặt khuyết tật chồng trực tiếp lên các vùng hoa văn vẽ tay có mật độ nét cao | Kiểm định khả năng triệt tiêu hoa văn tĩnh bằng phép vi sai đặc trưng |

```mermaid
flowchart TD
    IN["Ảnh mẫu RGBA sạch -> Mô hình 3D Vase3DSurfaceModel (trục Xc, bán kính R làm mịn, cos theta)"]
    G1["Nhóm 1: Crack (nứt tóc men, nứt miệng, nứt thân)"]
    G2["Nhóm 2: Chip (mẻ khuyết biên khoét Alpha, bóc vảy men)"]
    G3["Nhóm 3: Stain (ố trà/cà phê, mực xanh/đỏ, quẹt ma sát)"]
    GT["Gán nhãn tự động Ground-Truth JSON [x, y, w, h]"]
    SC["Tạo 5 kịch bản thử thách: D1 chuẩn | D2 lóa | D3 ánh sáng | D4 nghiêng góc | D5 hoa văn"]

    IN --> G1 --> GT
    IN --> G2 --> GT
    IN --> G3 --> GT
    GT --> SC
```

*Hình 3.3: Quy trình mô hình hóa bề mặt 3D `Vase3DSurfaceModel`, tổng hợp 3 nhóm khuyết tật vật lý và tạo 5 kịch bản kiểm thử `D1–D5` (kết hợp minh họa ảnh trực quan 5 kịch bản tại `docs/figures/benchmark_scenarios_showcase.png`).*

---

## 3.4. Chuẩn hóa Ánh sáng, Căn chỉnh Hình học 2 Tầng và Cửa lọc Lóa sáng

Khi khách hàng chụp bình gốm bằng điện thoại cầm tay, ảnh gửi về thường bị nghiêng nhẹ góc chụp và khác điều kiện ánh sáng so với ảnh mẫu chụp tại kho. Nếu lấy hai ảnh so sánh trực tiếp, chỉ cần lệch vài pixel hoặc lệch ánh sáng vàng/trắng cũng tạo ra rất nhiều vùng sai khác giả dọc theo hoa văn. Vì vậy, Tầng 2 thực hiện tuần tự 3 nhiệm vụ: **căn chỉnh hình học toàn cục**, **cân bằng sáng kết hợp căn chỉnh tinh cục bộ**, và **lọc bỏ đốm lóa phản xạ gương**.

### 3.4.1. Căn chỉnh hình học toàn cục phân cấp (`SIFT + RANSAC`)

Hệ thống trích xuất các điểm đặc trưng cục bộ `SIFT` trên hoa văn của ảnh mẫu và ảnh hoàn trả, ghép cặp hai chiều và dùng thuật toán `RANSAC` loại các cặp ghép nhiễu để tìm phép biến đổi hình học đưa ảnh mẫu về khớp với ảnh khách chụp. Quá trình ước lượng được thiết kế phân cấp từ đơn giản đến phức tạp nhằm tránh méo hình:

1. **Mức cơ bản — Biến đổi tương tự (`Partial Affine`, 4 bậc tự do):** Chỉ xử lý xoay, thu phóng đều và tịnh tiến. Đây là mức an toàn nhất, giúp giữ nguyên hình dáng tự nhiên của bình gốm và chịu được cả trường hợp đế gỗ làm kích thước bình trên khung ảnh bị thu nhỏ.
2. **Mức nâng cấp — Biến đổi `Affine` (6 bậc tự do) và Phối cảnh (`Homography`, 8 bậc tự do):** Khi ảnh bị chụp nghiêng ống kính khiến thân bình hơi méo phối cảnh, hệ thống sẽ thử nâng cấp sang phép biến đổi bậc cao hơn để ôm sát hoa văn. Tuy nhiên, nghiệm nâng cấp **chỉ được chấp nhận** khi có đủ số điểm khớp tin cậy, hình chiếu không bị kéo dãn/méo bất thường và sai số khớp (`RMSE`) giảm rõ rệt so với mức trước.
3. **Phương án dự phòng (`Silhouette Fallback`):** Trong trường hợp bình trơn ít hoa văn khiến `SIFT` không tìm đủ điểm khớp, hệ thống tự động lùi về căn tâm và tỷ lệ dựa trên khung bao đường viền thân bình để quá trình kiểm định không bị gián đoạn, đồng thời ghi nhận trạng thái căn chỉnh để các tầng sau nâng mức thận trọng.

### 3.4.2. Cân bằng ánh sáng (`Log-Retinex`) và Căn chỉnh tinh cục bộ bằng Dòng quang (`Optical Flow`)

Sau bước căn chỉnh toàn cục, vẫn còn hai nguồn sai lệch nhỏ: chênh lệch ánh sáng/màu đèn tại nhà khách hàng và độ lệch vài pixel do bề mặt bình cong 3D. Hệ thống xử lý tiếp bằng hai bước:

1. **Cân bằng ánh sáng và nhiệt độ màu (`Log-Retinex`):** Trên vùng bề mặt gốm hợp lệ (trừ vùng quá tối hoặc cháy sáng), hệ thống ước lượng sự chênh lệch độ sáng và độ lệch màu giữa ảnh khách chụp với ảnh mẫu thông qua một bề mặt chiếu sáng trơn bậc hai theo tọa độ không gian trên miền logarit. Sau đó, ảnh hoàn trả được chuẩn hóa ngược lại theo bề mặt này để khử đồng thời hiện tượng lệch ánh sáng một bên và lệch tông đèn vàng/trắng, đưa hai ảnh về cùng mặt bằng quang học trước khi so sánh.
2. **Căn chỉnh tinh cục bộ bằng dòng quang (`Farneback Optical Flow`):** Do bình gốm có dạng khối trụ cong 3D, một phép biến đổi phẳng toàn cục khó khớp tuyệt đối mọi vùng hoa văn. Hệ thống sử dụng dòng quang dày `Farneback` để dịch chuyển nhẹ từng vùng cho khớp hoa văn, đi kèm **3 cơ chế bảo vệ để không vô tình xóa mất khuyết tật thật**:
   - *Làm mịn trường dịch chuyển:* Trường dịch chuyển được làm mượt trên vùng rộng để chỉ bù độ lệch trơn của mặt cong thân bình, không bị hút vào làm biến mất các vết nứt hay vết ố nhỏ cục bộ.
   - *Giảm dịch chuyển về 0 ở sát đường biên bình:* Bảo toàn nguyên vẹn hình dáng mép miệng và đáy bình, tránh làm mất dấu các vết mẻ khuyết biên.
   - *Kiểm soát biến dạng và hiệu quả thực tế:* Giới hạn biên độ dịch chuyển nhỏ, đảm bảo bề mặt ảnh không bị gấp nếp/xé hình, và **chỉ giữ lại kết quả dòng quang** nếu độ sai lệch tổng thể giữa hai ảnh thực sự giảm rõ rệt sau khi căn chỉnh.

### 3.4.3. Cửa lọc phản xạ gương vật lý (`Glare Gate` & Mô hình phản xạ lưỡng sắc)

Lớp men gốm bóng phản xạ ánh đèn điện thoại rất mạnh, tạo ra các đốm chói cục bộ dễ bị nhận nhầm thành khuyết tật. Nếu đưa "đốm lóa" thành một nhãn riêng trong bộ phân loại nơ-ron (mô hình 5 lớp), hiện tượng **pha loãng xác suất Softmax (`Softmax Dilution`)** sẽ xảy ra: mô hình dễ phân vân giữa ánh sáng phản chiếu quanh mép vết nứt với đốm lóa đèn, khiến khả năng bắt vết nứt tóc mảnh bị suy giảm rõ rệt.

Do đó, hệ thống tách riêng khâu xử lý lóa thành **3 lớp lọc vật lý** đặt trước tầng phân loại:

1. **Cửa lọc lóa 4 đặc điểm vật lý (`Photometric Specular Glare Gate`):** Một vùng nghi vấn chỉ bị loại như đốm lóa đèn khi thỏa mãn đồng thời 4 đặc trưng trực quan: (i) độ sáng tăng vọt so với ảnh chuẩn, (ii) **không chứa điểm tối kiểu rãnh nứt**, (iii) hầu như không có độ lệch sắc độ màu, và (iv) xuất hiện các điểm cháy trắng bão hòa cảm biến. Điều kiện *không có rãnh tối* là chốt chặn quan trọng nhất: vết nứt cơ học thật dù bị ánh đèn rọi đè lên vẫn có rãnh nứt tối hấp thụ ánh sáng nên vẫn vượt qua cửa lọc.
2. **Lọc theo mặt nạ tiền xử lý (`ignore_mask`):** Loại bỏ những vùng nghi vấn nằm chồng phần lớn lên các khu vực cháy sáng/lóa gương đã được khoanh vùng sẵn ở Mục 3.2.3.
3. **Lọc lóa mềm theo tính chất phản xạ lưỡng sắc (Mô hình Shafer):** Với các vệt sáng phản chiếu nhẹ chưa chạm ngưỡng cháy trắng, hệ thống dựa trên quy luật quang học tự nhiên của ánh sáng trắng chiếu lên bề mặt men: đốm lóa trên men trơn làm bề mặt sáng lên mà không tạo cạnh nứt sắc nét; còn đốm lóa trên vùng hoa văn sẽ làm vùng đó **sáng hơn nhưng bạc màu đi** (độ bão hòa màu giảm so với mẫu chuẩn) — hoàn toàn trái ngược với vết ố bẩn thật vốn làm tối bề mặt hoặc làm đậm sắc màu.

```mermaid
flowchart TD
    IN["Ảnh chuẩn hóa 1024x1024 + Hồ sơ mẫu profile.pt"]
    G1["1. Căn chỉnh toàn cục: SIFT + RANSAC phân cấp (hoặc Silhouette Fallback)"]
    G2["2. Cân bằng ánh sáng và tông màu (Log-Retinex)"]
    G3["3. Căn chỉnh tinh mặt cong 3D (Farneback Optical Flow có làm mịn & bảo toàn biên)"]
    L1["4a. Cửa lọc lóa 4 đặc điểm vật lý + Mặt nạ ignore_mask"]
    L2["4b. Lọc lóa mềm theo phản xạ lưỡng sắc Shafer"]
    OUT["Cặp ảnh khớp hình học - đồng nhất ánh sáng & sạch đốm lóa sang Tầng 3"]

    IN --> G1 --> G2 --> G3
    G3 --> L1 --> OUT
    G3 --> L2 --> OUT
```

*Hình 3.4: Chuỗi chuẩn hóa ánh sáng, căn chỉnh hình học 2 tầng và cửa lọc phản xạ gương 3 lớp (trong Word đặt kèm ảnh đối chứng trực quan Glare Gate với vết nứt thật tại `docs/figures/glare_vs_crack_proof.png`).*

---

## 3.5. Động cơ Đề xuất Đa luồng và Kiểm chứng Không gian Song ánh `DINOv2`

Sau khi cặp ảnh đã khớp hình học, đồng nhất ánh sáng và loại bỏ đốm lóa ở Tầng 2, Tầng 3 thực hiện nhiệm vụ cốt lõi: **phát hiện các vùng nghi vấn trên bề mặt bình, phân loại nhóm khuyết tật và xác thực loại bỏ báo động giả do hoa văn hoặc lệch góc nhẹ**.

### 3.5.1. Đặc trưng nền tảng `DINOv2` đóng băng và phép vi sai triệt tiêu hoa văn

Thay vì tự huấn luyện một mạng CNN từ đầu trên tập dữ liệu gốm sứ quy mô vừa phải (dễ quá khớp và nhạy cảm với nét cọ hoa văn), hệ thống tận dụng mô hình nền tảng thị giác `DINOv2` (`dinov2_vits14`) đã được tiền huấn luyện tự giám sát trên 142 triệu ảnh tự nhiên:

- **Đóng băng toàn bộ trọng số (`Frozen Backbone`):** Giữ nguyên toàn bộ 12 khối Transformer (0 tham số huấn luyện lại) để bảo toàn khả năng hiểu cấu trúc vật liệu và độ ổn định khi gặp mẫu bình mới (`zero-shot`).
- **Biểu diễn lưới đặc trưng vi mô:** Ảnh đầu vào chuẩn hóa về `448×448` được chia thành lưới `32×32 = 1,024` ô ảnh (`patch` kích thước `14×14 px`), mỗi ô tạo ra một vector đặc trưng `384` chiều đã chuẩn hóa độ dài đơn vị ($L_2$).
- **Phép trừ vi sai triệt tiêu hoa văn tĩnh:** Vector sai khác giữa ảnh hoàn trả và ảnh mẫu chuẩn tại mỗi vị trí ô ảnh $p$ được tính bằng độ lệch tuyệt đối:
  $$\Delta f(p) = |f_{\text{ret}}(p) - f_{\text{ref}}(p)|$$
  - *Trên vùng hoa văn vẽ tay nguyên vẹn:* Nét vẽ hoa sen, cánh buồm xuất hiện giống nhau ở cùng vị trí trên cả hai ảnh nên $f_{\text{ret}}(p) \approx f_{\text{ref}}(p) \Rightarrow \Delta f(p) \approx \mathbf{0}$ (hoa văn tĩnh tự triệt tiêu).
  - *Trên vùng có khuyết tật mới xuất hiện:* Vết nứt, sứt mẻ hay dị vật làm phá vỡ cấu trúc bề mặt so với ảnh mẫu, khiến $\|\Delta f(p)\| \gg 0$.
- **Chống nhiễu thị sai cục bộ:** Khi chụp cầm tay, hoa văn trên mặt cong vẫn có thể lệch nhẹ 1–2 ô ảnh. Do đó, hệ thống kết hợp thêm **bản đồ tương thích hai chiều toàn cục (`Global Mutual Visibility`)** trên lưới `32×32` và phép kiểm tra **tương quan chéo bù dịch (`NCC Parallax Verify`)**: nếu một vùng nghi vấn thực chất chỉ là chi tiết hoa văn bị dịch nhẹ vài pixel so với ảnh mẫu, nó vẫn khớp tương quan cao trong vùng lân cận và sẽ bị loại bỏ.

### 3.5.2. Động cơ đề xuất ứng viên đa luồng bổ trợ (`Multi-Stream Proposal Engine`)

Mỗi dạng khuyết tật trên gốm sứ thể hiện dấu hiệu vật lý rất khác nhau: sợi chỉ/ruy-băng nổi bật rõ về màu sắc, mẻ vành miệng làm khuyết hình dáng đường biên, vết nứt tóc lại mảnh và ít lệch màu, trong khi vết ố mờ dễ nhận ra hơn trên không gian đặc trưng sâu. Vì vậy, thay vì phụ thuộc vào một bộ dò duy nhất, hệ thống vận hành đồng thời **6 nhóm luồng đề xuất ứng viên bổ trợ** (Bảng 3.2).

*Bảng 3.2: Tổng hợp 6 nhóm luồng đề xuất ứng viên trong `ReferencePipeline`.*

| Nhóm luồng | Tên luồng trong hệ thống | Tín hiệu đầu vào chính | Khuyết tật mục tiêu | Vai trò bổ trợ |
| --- | --- | --- | --- | --- |
| **Luồng 1** | `STREAM_CHROMATIC_S1` | Sắc độ màu trực tiếp trên thân bình (`ret_fg`) | Dải ruy-băng, sợi màu, vết mực ngoại lai | Không phụ thuộc vào ma trận căn chỉnh `SIFT`, bắt tốt dị vật màu đậm |
| **Luồng 2** | `STREAM_SIFT_DIFF` | Sai phân màu `CIE Lab` sau căn chỉnh + sàn nhiễu thích nghi `CFAR` | Nứt, mẻ, vết ố nói chung | Luồng chủ lực cân bằng cho cả 3 nhóm lỗi cơ bản |
| **Luồng 3** | `STREAM_BOUNDARY_CHIP` | Độ khuyết lõm giữa đường viền silhouette ảnh khách và ảnh mẫu | Mẻ vành miệng, mẻ cạnh đáy bình | Bắt các vết vỡ ăn khuyết ra ngoài mép bình |
| **Luồng 4** | `STREAM_GLAZE_HAIRLINE` / `CRATER` | Bộ lọc cạnh mảnh và hình thái tối cục bộ trên men sáng | Vết nứt tóc vi mô, vết rỗ men nhỏ | Bù đắp độ nhạy cho các vết nhỏ mà sai phân màu thô dễ sót |
| **Luồng 5** | `STREAM_DUALSCALE_SALIENT` | Bất thường nổi bật kết hợp hai thang độ (nhỏ & rộng) | Vết tổn hại có độ tương phản trung bình | Tăng độ phủ với vết lỗi không quá tối cũng không quá rực màu |
| **Luồng 6** | `STREAM_V10_DINOV2_PAIRWISE` | Bản đồ bất tương đồng đặc trưng sâu `DINOv2` độ phân giải cao | Dây tối màu, nứt/ố mờ nằm trên hoa văn phức tạp | Phát hiện các bất thường ngữ nghĩa – cấu trúc mà sai phân pixel đơn thuần bỏ sót |

### 3.5.3. Phân loại `CeramicDefectHead (CD-MLP)` và Bộ kiểm chứng không gian `SpatialPairwiseVerifier` (`Dual-Regime`)

Mọi ứng viên sinh ra từ các luồng trên đều đi qua tầng phân loại và kiểm chứng không gian để đảm bảo chỉ các khuyết tật vật lý thật mới được giữ lại:

1. **Tầng phân loại nơ-ron `CeramicDefectHead (CD-MLP)`:**
   - Thiết kế theo dạng tháp thu hẹp 3 tầng gọn nhẹ (`384 → 128 → 32 → 4`, sử dụng `LayerNorm`, `GELU`, `Dropout`, tổng cộng **53,860 tham số**), phân loại 4 lớp: *Men lành, Vết nứt, Sứt mẻ, Vết ố*.
   - Thay vì chỉ lấy đặc trưng tại một điểm tâm duy nhất, hệ thống gom đặc trưng có trọng số dọc theo toàn bộ đường bao của ứng viên (`Multi-Patch Contour-Weighted Pooling`) để giữ trọn thông tin hình dáng vết lỗi.
   - Huấn luyện trong 25 epoch bằng tối ưu `AdamW`, lịch giảm tốc độ học `Cosine Decay` và làm mịn nhãn (`Label Smoothing`) nhằm tránh dự đoán quá tự tin.
2. **Bộ kiểm chứng không gian song ánh `SpatialPairwiseVerifier`:**
   - *Lý do bổ sung:* `CD-MLP` phân loại dựa trên vector đặc trưng đã gom gọn nên đôi khi vẫn khó phân biệt giữa một vết lỗi thật với một vùng hoa văn bị lệch nhẹ do chụp cầm tay.
   - *Cơ chế hoạt động:* Với từng vùng ứng viên, hệ thống cắt cặp ảnh cục bộ `(ảnh mẫu, ảnh hoàn trả)` tại độ phân giải `224×224`, trích xuất lưới đặc trưng `DINOv2` kích thước `16×16` và đưa vào mạng tích chập không gian gọn nhẹ (**59,908 tham số**). Điểm mấu chốt của khối này là **kênh tương ứng song ánh lân cận**: nếu một chi tiết chỉ là nét hoa văn bị dịch nhẹ trong vùng lân cận, nó vẫn ghép cặp 1–1 được với ảnh mẫu nên sẽ bị loại bỏ; ngược lại, vết nứt/mẻ/dị vật mới sinh ra không có điểm tương ứng trên ảnh mẫu sẽ được xác nhận.
3. **Cơ chế chuyển chế độ kép (`Dual-Regime`):**
   Ảnh chụp trong điều kiện chuẩn và ảnh chụp cầm tay bằng điện thoại có mức sai lệch hình học khác nhau rõ rệt. Dựa trực tiếp vào sai số căn chỉnh `sift_rmse` đo ở Tầng 2, hệ thống tự động chọn bộ kiểm chứng phù hợp:
   - Khi `sift_rmse ≤ 1.2 px` (ảnh chuẩn, căn chỉnh rất sát): sử dụng **nhánh Studio** với ngưỡng quyết định tiêu chuẩn để tối đa hóa khả năng bắt lỗi nhỏ.
   - Khi `sift_rmse > 1.2 px` (ảnh di động cầm tay, có sai lệch phối cảnh/nhiễu camera): tự động chuyển sang **nhánh Phone** (huấn luyện thích nghi với nhiễu ảnh di động và dùng ngưỡng thận trọng hơn) để ngăn báo động giả trên ảnh sạch thực tế.

*Bảng 3.3: So sánh đặc tính kiến trúc giữa các hướng tiếp cận đối chứng và kiến trúc đề xuất.*

| Mô hình / Kiến trúc | Không gian đặc trưng | Cơ chế đối chứng | Tham số học | Khả năng chịu hoa văn & lệch góc (về mặt thiết kế) |
| --- | --- | --- | --- | --- |
| **M1: Heuristic CIELAB** | Màu `L*a*b*` ($\Delta E$) | Ngưỡng cắt cứng | 0 | Rất nhạy với lóa đèn và lệch sáng; khó bắt vết nứt mảnh |
| **M2: ResNet-50 + Linear** | Feature map CNN (`2048-d`) | Phân loại trực tiếp ảnh đơn | ~8.2K | Trường tiếp nhận cục bộ dễ nhầm nét cọ hoa văn với vết nứt |
| **M3: CLIP (ViT-B/16) + Linear** | Visual token (`512-d`) | Phân loại trực tiếp | ~2.1K | Thiên về ngữ nghĩa toàn cảnh, kém nhạy với khuyết tật vi mô; nặng bộ nhớ |
| **M4: DINOv2 Cosine thuần** | Patch token (`384-d`) | Khoảng cách Cosine trực tiếp | 0 | Nhanh, giữ cấu trúc cục bộ tốt nhưng ranh giới tuyến tính cứng, dễ bị nhiễu bởi lóa và dịch patch |
| **M5: DINOv2 + CD-MLP** | Vi sai $\Delta f$ (`384-d`) | Trừ vi sai + MLP 3 tầng + Glare Gate | ~53.9K | Triệt tiêu tốt hoa văn tĩnh trên ảnh chuẩn, nhưng vẫn suy giảm khi lệch góc mạnh (`D4`) |
| **Hệ thống đề xuất (Đa luồng + CD-MLP + SpatialPairwiseVerifier Dual-Regime)** | Kết hợp vật lý + `DINOv2` lưới `32×32` & `16×16` | Căn chỉnh 2 tầng + 6 luồng + song ánh lân cận + chuyển nhánh `Studio/Phone` | ~53.9K (MLP) + ~59.9K/nhánh (Verifier) | Bù lệch góc cầm tay, kiểm chứng song ánh chống FP trên hoa văn và thích nghi trực tiếp ảnh điện thoại |

```mermaid
flowchart TD
    IN["Cặp ảnh đã căn chỉnh & chuẩn hóa sáng từ Tầng 2"]
    S["Động cơ đề xuất 6 luồng bổ trợ (Sắc độ, SIFT-Diff, Khuyết biên, Nứt/Rỗ men, Đa thang độ, DINOv2)"]
    DINO["Trích xuất đặc trưng DINOv2 đóng băng (lưới 32x32, vi sai |f_ret - f_ref| + NCC Parallax)"]
    MLP["Phân loại CeramicDefectHead (CD-MLP: 384 -> 128 -> 32 -> 4)"]
    SW{"Kiểm tra độ lệch căn chỉnh (sift_rmse <= 1.2 px?)"}
    ST["SpatialPairwiseVerifier - Nhánh Studio (lưới 16x16 song ánh)"]
    PH["SpatialPairwiseVerifier - Nhánh Phone (lưới 16x16 song ánh, ngưỡng thận trọng)"]
    OUT["Danh sách ứng viên khuyết tật đã xác thực sang Tầng 4"]

    IN --> S
    IN --> DINO
    S --> MLP
    DINO --> MLP
    MLP --> SW
    SW -- "Có (ảnh chuẩn)" --> ST --> OUT
    SW -- "Không (ảnh điện thoại)" --> PH --> OUT
```

*Hình 3.5: Kiến trúc Tầng 3 kết hợp động cơ đề xuất 6 luồng, phân loại `CD-MLP` và kiểm chứng không gian song ánh `SpatialPairwiseVerifier` theo cơ chế `Dual-Regime`.*

---

## 3.6. Hoàn thiện Vùng lỗi (`Support Completion`), Khôi phục trên $SE(2)$ và Khử trùng lặp Đa góc 3D

Sau Tầng 3, hệ thống đã xác định được vị trí đáng tin cậy của các khuyết tật, nhưng vẫn còn hai bài toán thực tế cần xử lý ở Tầng 4 và Tầng 5: (i) trên từng ảnh 2D, các lỗi mảnh dài (dây tối màu, dải ruy-băng, vết nứt dài) khi cắt ngang vùng hoa văn đậm dễ bị đứt đoạn, cụt chiều dài hoặc thậm chí thiếu mầm phát hiện ban đầu; và (ii) trên tổng thể 4 ảnh, khuyết tật nằm ở vùng giáp ranh hai góc chụp liền kề dễ bị đếm lặp.

### 3.6.1. Pillar 1A — Hoàn thiện sắc độ trắc địa (`Chromatic Geodesic Hysteresis`)

Với các dị vật có màu sắc nổi bật (như dải ruy-băng đỏ/xanh hoặc băng dính dán trên thân bình), phần vắt ngang qua nét hoa văn tối thường bị đứt thành nhiều mảnh rời hoặc chỉ bắt được phần nằm trên nền men trắng. **Pillar 1A** giải quyết tình trạng này bằng cơ chế lan truyền trắc địa hai ngưỡng trong không gian màu:

- **Nối liền theo độ liên tục sắc độ:** Xuất phát từ các mảnh mầm tin cậy đã được Luồng 1 xác nhận, thuật toán cho phép vùng mặt nạ lan rộng liên tục sang các điểm ảnh kề cận mang cùng tông sắc độ ngoại lai, nhờ đó nối liền các đoạn bị đứt gãy và phủ đủ toàn bộ chiều dài dải dị vật.
- **Hai cơ chế bảo vệ chống lỗi biên và sai nhãn:**
  1. *Chặn khoảng cách tràn ngoài đường viền bình chuẩn:* Cho phép mặt nạ lan ra một khoảng hợp lý bên ngoài đường viền bình mẫu để giữ trọn phần ruy-băng thõng ra khỏi mép bình, nhưng chặn không cho nhảy sang các vật thể nền còn sót sau tách nền (ví dụ đồ vật đặt gần bình).
  2. *Phân loại dải vòm theo độ đặc hình học (`solidity`):* Các dải ruy-băng uốn cong qua đỉnh bình tạo thành khung bao gần vuông nên dễ bị nhầm với vết ố (`stain`). Dựa vào đặc điểm phần rỗng bên trong khung bao rất lớn (độ đặc thấp), hệ thống phân loại lại chính xác về nhãn `ribbon`.

### 3.6.2. Pillar 2B và Pillar 1B — Gieo mầm toàn cục và Đường cong Elastica trên không gian $SE(2)$

Khác với dị vật có màu rực rỡ, sợi dây tối màu hoặc vết nứt dài không nổi bật về sắc độ mà chủ yếu tạo ra một **rãnh tối mảnh có hướng liên tục**. Khi đi qua vùng hoa văn dày (như cánh buồm, hoa sen), các bộ phát hiện cục bộ dễ làm đứt khúc vết lỗi hoặc thậm chí bỏ sót hoàn toàn (không có mầm — *zero-seed*).

Để xử lý, hệ thống biểu diễn ảnh trong **không gian vị trí – hướng $SE(2) = \mathbb{R}^2 \times S^1$**: tại mỗi điểm ảnh, bộ lọc Hessian đa thang độ trích xuất đồng thời cường độ gờ tối và góc tiếp tuyến cục bộ. Nhằm tối ưu tốc độ trên CPU, bản đồ $SE(2)$ chỉ được tính một lần duy nhất trên vùng quan tâm cắt kích thước chẵn ở độ phân giải giảm một nửa (giảm thời gian xử lý khoảng 5–6 lần, tránh lệch pha nội suy) và dùng chung bộ nhớ đệm cho hai trụ cột liên tiếp:

1. **Pillar 2B — Gieo mầm tuyến tính toàn cục không cần seed (`_seed_global_se2_elastica`):**
   - Chỉ kích hoạt khi ảnh đã căn chỉnh `SIFT` đạt độ tin cậy (tự tắt ở chế độ dự phòng `Silhouette Fallback`) và chỉ quét trên vùng chưa có phát hiện từ các luồng trước.
   - Các điểm gờ tối nổi bật được xác thực tính "mới xuất hiện" qua **kiểm chứng kép bảo thủ**: kiểm tra đồng thời tại tọa độ chưa dịch chuyển và tọa độ đã bù dịch tương quan cục bộ (`NCC`) nhằm loại bỏ các nét hoa văn chỉ bị lệch nhẹ do góc chụp.
   - Từ mầm đã xác thực, thuật toán dò theo hướng tiếp tuyến hai chiều và áp dụng **bộ lọc hình học tuyến tính** (yêu cầu đoạn dò đủ dài, độ thẳng cao — tỷ số dây cung trên chiều dài cung lớn — và tổng góc quay có dấu nhỏ). Bộ lọc này tách bạch rõ ràng giữa sợi dây/vết nứt kéo dài với các đường viền hoa văn cánh hoa uốn cong khép kín.
2. **Pillar 1B — Đường cong Elastica 2 tầng hoàn thiện chiều dài lỗi (`_complete_linear_se2_elastica`):**
   - Nhận tất cả các mầm tuyến tính (từ Tầng 3 hoặc từ Pillar 2B) và theo dấu mượt theo hướng tiếp tuyến về hai phía qua các vùng hoa văn che khuất.
   - Đánh giá độ tin cậy theo giá trị trung vị dọc toàn bộ quỹ đạo (tránh bị nhiễu bởi một điểm đơn lẻ), biến các khung vuông rời rạc thành một đường bao mảnh liền mạch ôm sát toàn thân dây/vết nứt, đồng thời làm sạch các vết dư không thuộc đường bao cuối trên bản đồ nhiệt trực quan.

### 3.6.3. Hợp nhất mảnh và khử trùng lặp theo khoảng cách đường bao thực

Một lỗi mảnh nằm chéo (như sợi dây hoặc vết nứt dài) tạo ra khung bao hình chữ nhật (`bounding box`) có hai góc trống rất rộng. Nếu gộp mảnh hoặc loại trùng lặp chỉ dựa vào độ chồng lấn của khung hình chữ nhật, một vết lỗi thứ hai nằm độc lập trong góc trống đó sẽ dễ bị "nuốt oan".

Để khắc phục, hệ thống thay thế tiêu chí khoảng cách khung hình chữ nhật bằng **khoảng cách Euclid thực giữa tập điểm đường bao (`contour`)** và **độ chồng lấn mặt nạ điểm ảnh thực** trong các bước nối mảnh thẳng hàng và khử trùng lặp chéo lớp. Nhờ đó, hai khuyết tật gần nhau về khung bao nhưng tách rời trên bề mặt gốm vẫn được giữ nguyên độc lập.

*Bảng 3.4: Đối chiếu 3 trụ cột Hoàn thiện vùng lỗi và Khôi phục trên $SE(2)$.*

| Trụ cột | Bài toán giải quyết | Yêu cầu mầm (seed) | Cơ chế chống báo động giả chính | Phạm vi giới hạn |
| --- | --- | --- | --- | --- |
| **Pillar 1A** (`Chromatic Geodesic`) | Nối liền & phủ đủ chiều dài dải ruy-băng, băng dính màu bị đứt đoạn | Cần mầm màu ban đầu từ Luồng 1 | Chặn khoảng cách tràn ngoài silhouette chuẩn; hấp thụ theo chồng lấn mặt nạ thực | Hiện tập trung vào dải màu nổi bật (đỏ, xanh dương); chưa bao phủ nhóm màu xanh lá/vàng thuần |
| **Pillar 2B** (`Global SE(2) Seeding`) | Phát hiện dây tối màu / vết nứt dài nằm trọn trên nền hoa văn dày | **Không cần seed** (tự gieo mầm toàn cục) | Kiểm chứng kép chưa dịch + bù dịch `NCC`; đồng thuận nhiều điểm dọc đường; lọc độ thẳng & tổng góc quay có dấu | Chỉ áp dụng cho lỗi tuyến tính dài, tương đối thẳng và ảnh căn chỉnh `SIFT` tốt (không bắt nứt ngắn hoặc vòng kín) |
| **Pillar 1B** (`SE(2) Elastica`) | Nối liền & mở rộng đủ chiều dài vết nứt / sợi dây từ mầm cục bộ | Cần mầm tuyến tính từ Tầng 3 hoặc Pillar 2B | Độ tin cậy trung vị dọc quỹ đạo; xóa vùng dư khỏi heatmap; bảo vệ theo khoảng cách contour | Phụ thuộc độ tương phản rãnh tối cục bộ dọc theo hướng tiếp tuyến |

```mermaid
flowchart TD
    IN["Danh sách khuyết tật từ Tầng 3"]
    F1["1. Hợp nhất mảnh nứt thẳng hàng & mảnh ố gần nhau (kiểm khoảng cách đường bao thực)"]
    P1A["2. Pillar 1A: Lan truyền sắc độ trắc địa + Chặn biên tràn nền + Nhãn ruy-băng vòm"]
    P2B["3. Pillar 2B: Tính bản đồ SE(2) (dùng chung cache) & Gieo mầm tuyến tính không cần seed"]
    P1B["4. Pillar 1B: Theo dấu đường cong Elastica 2 tầng hoàn thiện toàn chiều dài dây/vết nứt"]
    SUP["5. Khử trùng lặp chéo lớp theo khoảng cách đường bao & Xuất ảnh 3 khung hình"]
    OUT["Danh sách khuyết tật hoàn thiện của từng góc nhìn sang Tầng 5"]

    IN --> F1 --> P1A --> P2B --> P1B --> SUP --> OUT
```

*Hình 3.6: Chuỗi xử lý Tầng 4 gồm hợp nhất mảnh, 3 trụ cột hoàn thiện/khôi phục vùng lỗi và khử trùng lặp theo đường bao thực (trong Word đặt kèm ảnh minh họa thực tế sợi dây đen `02b2aaa6` và dải xanh `b4b3df28`).*

### 3.6.4. Thuật toán Khử trùng lặp Khuyết tật Đa góc 3D (`Bidirectional 3D Cross-View Deduplication`)

Khi bình gốm xoay qua 4 góc chụp trực giao ($0^\circ, 90^\circ, 180^\circ, 270^\circ$), vùng giáp ranh giữa hai mặt liền kề (vùng góc khoảng $30^\circ$–$60^\circ$) sẽ xuất hiện đồng thời trên cả hai bức ảnh. Nếu không khử trùng lặp, một vết lỗi nằm ở vùng giao thoa này sẽ bị đếm thành 2 khuyết tật độc lập.

1. **Hệ tọa độ chuẩn hóa bất biến theo khung bình:** Để so sánh vị trí vết lỗi giữa hai góc chụp mà không phụ thuộc độ phân giải ảnh hay khoảng cách đặt điện thoại, hệ thống chuẩn hóa tọa độ tâm $(x_c, y_c)$ và chiều cao $h$ của mỗi khuyết tật theo khung bao thân bình $(x_{\text{vase}}, y_{\text{vase}}, W_{\text{vase}}, H_{\text{vase}})$:
   $$x_{\text{norm}} = \frac{x_c - x_{\text{vase}}}{W_{\text{vase}}}, \qquad y_{\text{norm}} = \frac{y_c - y_{\text{vase}}}{H_{\text{vase}}}, \qquad h_{\text{norm}} = \frac{h}{H_{\text{vase}}}$$
2. **Ràng buộc ghép cặp hai chiều và Hàm chi phí tổng hợp (`Composite Cost`):**
   Hệ thống định nghĩa tập cặp góc nhìn liền kề vô hướng (`front–left`, `left–back`, `back–right`, `right–front`), giúp thuật toán hoàn toàn bất biến với việc khách xoay bình thuận hay ngược chiều kim đồng hồ. Hai khuyết tật $A$ và $B$ thuộc hai góc kề chỉ được xét là cùng một vết lỗi vật lý khi thỏa mãn đồng thời **3 ràng buộc cứng**:
   - *Ràng buộc mép giáp ranh đối xứng:* Một vết nằm gần mép phải của góc này ($x_{\text{norm}} \ge 0.70$) và vết kia nằm gần mép trái của góc kề ($x_{\text{norm}} \le 0.30$), hoặc ngược lại.
   - *Ràng buộc đồng cao độ:* Chênh lệch cao độ chuẩn hóa $|\Delta y_{\text{norm}}| = |y_{\text{norm}}(A) - y_{\text{norm}}(B)| \le 0.05$.
   - *Ràng buộc tương thích loại lỗi:* Hai phát hiện có cùng loại nhãn, hoặc thuộc cặp tuyến tính tương thích `{"crack", "thread"}` (trường hợp sợi dây dài bị nhận là `thread` ở một góc và `crack` ở góc kề sẽ được hợp nhất về nhãn đại diện `thread`).

   Khi vượt qua 3 ràng buộc cứng, thuật toán đánh giá mức độ tương đồng tổng hợp qua **hàm chi phí `Composite Cost`**:
   $$C(A, B) = 0.40\,D_{\text{pos}} + 0.35\,D_{\text{size}} + 0.25\,D_{\text{shape}} \le 0.38$$
   trong đó:
   $$D_{\text{pos}} = \min\!\left(1,\ \frac{|\Delta y_{\text{norm}}|}{0.05}\right), \qquad D_{\text{size}} = \frac{|S_A - S_B|}{\max(S_A, S_B)}, \qquad D_{\text{shape}} = \frac{|\text{asp}_A - \text{asp}_B|}{\max(\text{asp}_A, \text{asp}_B)}$$
   với $S$ là diện tích vùng lỗi và $\text{asp} = \max(w, h) / \min(w, h)$ là tỷ lệ hình dáng khung bao. Nếu $C(A, B) \le 0.38$, hai phát hiện được gộp thành **1 khuyết tật 3D duy nhất**, giữ lại góc quan sát đại diện cho báo cáo tổng hợp cấp phiên.

```mermaid
flowchart TD
    IN["Tập khuyết tật của 4 góc nhìn (front, back, left, right)"]
    N1["1. Chuẩn hóa tọa độ (x_norm, y_norm, h_norm) theo khung bao thân bình"]
    C1["2. Xét từng cặp khuyết tật (A, B) thuộc 2 góc nhìn liền kề vô hướng"]
    C2{"3. Thỏa 3 ràng buộc cứng? (Mép >=0.70 & <=0.30 | |dy|<=0.05 | Cùng nhãn hoặc crack/thread)"}
    COST{"4. Tính Composite Cost: 0.40*D_pos + 0.35*D_size + 0.25*D_shape <= 0.38?"}
    M["Hợp nhất thành 1 khuyết tật 3D duy nhất (ưu tiên nhãn thread nếu cặp crack/thread)"]
    K["Giữ nguyên 2 khuyết tật độc lập (ghi log cặp bị loại)"]
    OUT["Xuất unique_defects, total_defects và Phán quyết phiên"]

    IN --> N1 --> C1 --> C2
    C2 -- "Không" --> K --> OUT
    C2 -- "Có" --> COST
    COST -- "Có" --> M --> OUT
    COST -- "Không" --> K
```

*Hình 3.7: Quy trình khử trùng lặp khuyết tật đa góc 3D hai chiều dựa trên tọa độ chuẩn hóa và hàm chi phí tổng hợp `Composite Cost`.*

---

## 3.7. Thực nghiệm, Đối chuẩn Mô hình và Đánh giá Toàn diện Module Đổi trả

Để chứng minh khách quan hiệu quả của từng thành phần trong kiến trúc đề xuất, quá trình thực nghiệm được thiết kế theo **2 cấp độ tăng tiến**:
- **Cấp độ 1:** Đối chuẩn 5 mô hình phân loại đơn lẻ (`M1–M5`) trên 5 kịch bản thử thách (`D1–D5`) nhằm khẳng định lý do lựa chọn nền tảng `DINOv2 + CD-MLP`, đồng thời chỉ rõ giới hạn cố hữu khi chỉ phân loại đơn lẻ từng vùng ảnh.
- **Cấp độ 2:** Đánh giá toàn bộ pipeline tích hợp (`ReferencePipeline` 5 tầng) qua nghiên cứu cắt bỏ (ablation) trên 306 ảnh phân tầng `D1–D4`, kiểm định độ sạch báo động giả (FP) trên tập ảnh sạch thực tế, 6 ca kiểm thử đối kháng và các phiên chụp di động thực tế.

### 3.7.1. Môi trường thực nghiệm và bộ dữ liệu đánh giá

- **Môi trường phần mềm:** Python 3.10+, PyTorch (suy luận CPU đa luồng), OpenCV, ONNX Runtime (`u2netp`/`rembg`), backbone `dinov2_vits14` đóng băng.
- **Các tập dữ liệu kiểm chứng:**
  1. *Tập đối chuẩn 5 kịch bản `D1–D5`:* Sinh từ 20 mã bình gốm Bát Tràng theo Mục 3.3, trong đó bộ đánh giá End-to-End phân tầng gồm **306 ảnh** (`57` ảnh `D1`, `57` ảnh `D2`, `57` ảnh `D3`, `135` ảnh `D4` nghiêng góc) và `57` ảnh `D1` đo độ phủ khung bao (`Box-IoU`).
  2. *Tập ảnh sạch chống báo động giả (`Zero-FP`):* `30` ảnh Studio nguyên vẹn, `20` ảnh điện thoại sạch thực (holdout), `24` ảnh thuộc 6 phiên upload sạch thực tế và `8` ảnh sạch kiểm thử vật lý.
  3. *Bộ kiểm thử đối kháng & phiên di động thực tế:* 6 ca stress-test (`S1–S4, S6, S7`) và các phiên chụp thực tế có khuyết tật đa dạng (`02b2aaa6`, `b4b3df28`, `b85d5279`, `e5a41425`, `B5`).

### 3.7.2. Cấp độ 1 — Đối chuẩn 5 mô hình phân loại đơn lẻ (`M1–M5`)

*Bảng 3.5: Kết quả đối chuẩn 5 mô hình ở cấp độ phân loại đơn lẻ trên bộ kịch bản `D1–D5`.*

| Mã | Mô hình | Số tham số học | Accuracy (`D1`) | Accuracy (`D2–D5`) | Macro F1 | FAR (`D2` Lóa) | Bộ nhớ trọng số | Ghi chú tốc độ suy luận |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **M1** | Heuristic CIELAB (ngưỡng $\Delta E$) | 0 | 54.6% | 40.1% | 0.2956 | 73.9% | 0 KB | `0.24 ms` (tính trực tiếp) |
| **M2** | ResNet-50 + Linear Head | 8,196 | 75.0% | 43.3% | 0.4844 | 91.4% | 97.8 MB | `0.31 ms` (tầng head)* |
| **M3** | CLIP (ViT-B/16) + Linear Head | 2,052 | 75.3% | 36.7% | 0.3715 | 100.0% | 340.0 MB | `451.03 ms` (gồm cả backbone) |
| **M4** | DINOv2 Cosine thuần (Zero-shot) | 0 | 64.9% | 51.3% | 0.3921 | 84.4% | 84.2 MB | `0.09 ms` (so khớp cosine)* |
| **M5** | **DINOv2 + CD-MLP + Glare Gate** | **53,860** | **80.9%** | **56.3%** | **0.5917** | **28.7%** | **84.4 MB** | **`0.41 ms` (tầng MLP head)*** |

*\*Ghi chú minh bạch hệ quy chiếu độ trễ: Với M2, M4 và M5, con số dưới 1 ms đo riêng bước phân loại trên đặc trưng đã trích xuất sẵn; riêng M3 đo cả quá trình trích xuất backbone CLIP. Thời gian chạy toàn bộ pipeline thực tế trên CPU được báo cáo đầy đủ ở Mục 3.7.3.*

**Nhận xét chính từ Cấp độ 1:**
- **M1 (CIELAB)** sụp đổ dưới ánh đèn lóa (`FAR = 73.9%`) và bỏ sót vết nứt tóc mảnh có độ lệch màu nhỏ.
- **M2 (ResNet-50)** dễ nhầm nét cọ hoa văn nghệ nhân với vết nứt và có tỷ lệ báo giả rất cao dưới lóa sáng (`FAR = 91.4%`).
- **M3 (CLIP)** thiên về ngữ nghĩa toàn cảnh nên kém nhạy với khuyết tật vi mô (`FAR = 100%` trên `D2`) và quá nặng (`340 MB`).
- **M4 (DINOv2 Cosine)** giữ cấu trúc cục bộ tốt hơn nhưng khoảng cách tuyến tính không đủ linh hoạt trước lóa sáng (`FAR = 84.4%`) và lệch góc.
- **M5 (DINOv2 + CD-MLP + Glare Gate)** vượt trội cả 4 mô hình đối chứng (`Acc D1 = 80.9%`, `Macro F1 = 0.5917`, giảm mạnh `FAR D2` xuống `28.7%`). Tuy nhiên, khi chỉ dùng M5 đơn lẻ mà chưa có căn chỉnh hình học 2 tầng và bộ kiểm chứng không gian song ánh, hiệu năng vẫn giảm mạnh khi ảnh nghiêng góc (`D4 FAR = 78.51%`) hoặc thiếu sáng (`D3 = 47.59%`). Đây chính là động lực trực tiếp để xây dựng kiến trúc tích hợp 5 tầng ở Cấp độ 2.

### 3.7.3. Cấp độ 2 — Đánh giá toàn bộ Pipeline tích hợp và Nghiên cứu cắt bỏ (Ablation)

Khi kết hợp đầy đủ **căn chỉnh hình học 2 tầng + 6 luồng đề xuất + `SpatialPairwiseVerifier Dual-Regime` + hoàn thiện vùng lỗi `Pillar 1A / 1B / 2B`**, chất lượng toàn hệ thống có bước nhảy vượt bậc trên cùng bộ kịch bản thử thách (Bảng 3.6).

*Bảng 3.6: Tiến hóa hiệu năng hệ thống End-to-End trên 306 ảnh phân tầng `D1–D4`, 57 ảnh Box-IoU `D1` và tập sạch.*

| Phiên bản hệ thống | `D1–D3` MacroF1 | `D4` MacroF1 | **Tổng `MeanMF1`** | `D1` `crack MeanIoU` | `D1` `stain MeanIoU` | FP trên tập sạch | Tốc độ nhánh $SE(2)$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M5 đơn lẻ (cấp phân loại patch) | — | — | `0.5917` | — | — | Cao (dưới lóa/nghiêng) | Không có |
| Pipeline V12 Dual-Regime (trước Support Completion) | — | — | `0.9525` | `0.6981` | `0.6614` | `0` FP | Không có |
| Pipeline + Pillar 1A / 1B v3 | `0.9734` | `0.9142` | `0.9586` | `0.7218` | `0.6682` | `0` FP | `~890–1,020 ms` |
| **Pipeline đề xuất hoàn chỉnh (+ Pillar 2B + $SE(2)$ tối ưu + chống nuốt contour)** | **`0.9734`** | **`0.9176`** (`+0.0034`) | **`0.9595`** (`+0.0009`) | **`0.7416`** (`+0.0435` vs gốc) | **`0.6682`** | **`0` FP tuyệt đối** | **`mean 148.6 ms`** (nhanh ~5–6×) |

**Các kết quả định lượng nổi bật đã xác thực:**
1. **Không có suy giảm trên toàn bộ 306 ảnh `D1–D4`:** Các tập `D1`, `D2`, `D3` cùng đạt `MacroF1 = 0.9734` (`chip F1 = 1.0000`, `stain F1 = 0.9730`, `crack F1 = 0.9474`); tập nghiêng góc khó nhất `D4` (`135` ảnh) tăng từ `0.9142` lên **`0.9176`** nhờ giảm `crack FP` từ `5` xuống `4` (`crack F1` tăng lên `0.8966`).
2. **Cải thiện rõ rệt độ đầy đủ khung bao (`Box-IoU` trên 57 ảnh `D1`):** Không có ảnh nào bị giảm IoU (`0/57` hồi quy); `crack MeanIoU` tăng từ `0.6981` lên **`0.7416`** (ví dụ ca `B13_01_front_crack_00` gom 2 mảnh tách thành 1 giúp IoU tăng `0.282 → 0.718`, ca `B9_01_front_crack_00` nối đủ chiều dài giúp IoU tăng `0.408 → 0.798`).
3. **Giữ sạch tuyệt đối báo động giả (`Zero-FP`):** Ghi nhận **`0/30` FP** trên ảnh Studio sạch, **`0/20` FP** trên ảnh điện thoại holdout sạch thực, **`0/24` FP** trên 6 phiên upload sạch thật và **`0/8` FP** trên unit test vật lý; riêng `Pillar 2B` có **`0` lần kích hoạt giả** trên cả 306 ảnh `D1–D4`.
4. **Đạt `6/6` ca kiểm thử đối kháng (`S1–S4, S6, S7`):** Hợp nhất đúng dải đỏ đứt đoạn (`S1`), tách đúng 2 vết ố gần nhau (`S2`), **bắt trúng sợi dây xám không có seed nằm 100% trên nền hoa văn cánh buồm (`S3`)**, giữ đúng vết nứt ngắn sát họa tiết (`S4`), không nuốt oan vết nứt thứ hai trong góc trống của khung bao chéo (`S6`), và gộp chuẩn cặp `{thread, crack}` trong khử trùng lặp 3D (`S7`).
5. **Tốc độ xử lý:** Tối ưu bản đồ $SE(2)$ giảm thời gian từ `~890–1,020 ms` xuống trung bình **`148.6 ms`** (tối đa `192.3 ms`), riêng Pillar 1B chỉ còn trung bình **`5.0 ms`**. Trên CPU thông thường, tổng thời gian kiểm định trọn phiên 4 góc thực tế đạt khoảng **`18.5–25.8 giây/phiên`** (tương đương `~4.6–6.4 giây/ảnh`).

### 3.7.4. Kiểm chứng trên các phiên chụp di động thực tế và Khử trùng lặp 3D

*Bảng 3.7: Kết quả kiểm định thực tế trên các phiên chụp di động đa dạng.*

| Mã phiên | Sản phẩm & Loại lỗi thực tế | Số lỗi thô → Sau 3D Dedup | Kết quả nhận diện chính | Ý nghĩa kiểm chứng |
| --- | --- | --- | --- | --- |
| **`02b2aaa6`** | `B22` — Sợi dây đen vắt dài qua hoa văn cánh buồm (`front`) | `1 → 1` (`25.8s`) | `THREAD (95%)`, `bbox [625, 180, 115, 685]`, 3 góc kia `INTACT` | Pillar 1B bám liền mạch toàn thân dây, sạch bóng nhiễu Panel 2 |
| **`b4b3df28`** | `B22` — Dải băng xanh xuất hiện ở 2 góc kề (`back` & `right`) | `2 → 1` (`18.5s`) | `RIBBON (96%)` trên cả 2 góc; 3D Dedup gộp còn `1` (`Δy = 0.0139`, `cost = 0.213`) | Pillar 1A phủ trọn chiều dài dải xanh + 3D Dedup loại bỏ đếm lặp chính xác |
| **`b85d5279`** | `B22` — Ruy-băng đỏ vòm đỉnh bình, có nắp hũ đỏ ở nền | `4/4` góc `RIBBON` | Cả 4 góc đều phân loại đúng `RIBBON (96%)`, dừng sạch trước nắp hũ nền | Xác thực quy tắc `solidity` cho dải vòm và giới hạn tràn biên ngoài silhouette |
| **`e5a41425`** | `B15` — Vết nứt đen dài `~185 px` chụp qua màn hình có sọc moiré | `1 → 1` | `CRACK (92%)`, `bbox [526, 142, 122, 155]` (`STREAM_SE2_ELASTICA_GLOBAL`) | Chứng minh **Pillar 2B zero-seed** cứu được vết nứt thật mà 6 luồng cũ bỏ sót |
| **`B5 (test_loi)`** | `B5` — 2 vết lỗi nằm vùng giáp ranh 2 góc kề `front` & `left` | `4 → 2` | Gộp chuẩn 4 phát hiện thô thành 2 lỗi vật lý (`Δy₁ = 0.0006`, `Δy₂ = 0.0142`) | Khẳng định khả năng giảm 50% đếm trùng lặp đa góc |

*Hình 3.8: Minh họa trực quan kết quả kiểm định 3 khung hình trên các phiên di động thực tế (`02b2aaa6/front`, `b4b3df28/back–right`, `b85d5279/left`, `e5a41425/front`) và đối chứng khử trùng lặp 3D (`docs/figures/cross_view_dedup_proof.png`).*

### 3.7.5. Đánh giá khách quan 2 mặt: Hiệu quả đạt được và Giới hạn còn tồn tại

**A. Hiệu quả đã chứng minh:**
1. Kiến trúc lai 5 tầng giải quyết thành công khoảng cách từ mô hình phân loại đơn lẻ (`Macro F1 = 0.5917`) lên hệ thống vận hành thực tế (`MeanMF1 = 0.9595` trên `D1–D4`, `0` báo động giả trên toàn bộ tập sạch).
2. Ba trụ cột `Pillar 1A / 1B / 2B` kết hợp chống nuốt theo khoảng cách đường bao không chỉ cải thiện rõ chất lượng bám biên (`D1 crack MeanIoU` lên `0.7416`) mà còn mở khóa khả năng bắt lỗi tuyến tính không cần seed trên nền hoa văn phức tạp với chi phí tính toán thấp (`~149 ms` cho bản đồ $SE(2)$).
3. Khử trùng lặp đa góc 3D vận hành ổn định trên cả dữ liệu thử nghiệm (`B5`) lẫn phiên chụp điện thoại thật (`b4b3df28`).

**B. Giới hạn thực tế và hướng cải tiến:**
1. **Độ nhạy trên góc nghiêng mạnh (`D4`):** Trong 306 ảnh `D1–D4`, phần lớn ca bỏ sót (`12/18` FN) tập trung ở tập nghiêng góc `D4` (chủ yếu là vết mẻ `chip` nhỏ và nứt ngắn bị biến dạng phối cảnh), đồng thời `12/13` ca FP xuất phát từ `STREAM_V10_DINOV2_PAIRWISE`. Đây là hai điểm cần ưu tiên tinh chỉnh nếu muốn đẩy `MeanMF1` vượt mốc `0.97+`.
2. **Phạm vi có chủ đích của Pillar 2B và Pillar 1A:** Để giữ `0` FP, Pillar 2B chỉ kích hoạt với lỗi tuyến tính đủ dài, tương đối thẳng và ảnh căn chỉnh `SIFT` tốt (không bắt nứt ngắn hoặc vòng kín). Trong khi đó, nhóm dị vật màu xanh lá hoặc vàng thuần chưa nằm trong dải sắc độ mục tiêu của Luồng 1 và Pillar 1A.
3. **Độ trễ trên CPU:** Thời gian kiểm định trọn phiên 4 góc trên CPU hiện ở mức `18–26 giây` (chủ yếu do trích xuất `DINOv2` và căn chỉnh dòng quang); khi triển khai thực tế với lưu lượng lớn, nên tăng tốc suy luận `DINOv2` trên GPU hoặc ONNX FP16 để rút thời gian xuống dưới `3–5 giây/phiên`.


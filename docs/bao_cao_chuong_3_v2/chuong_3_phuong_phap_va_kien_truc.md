# CHƯƠNG 3: MÔ HÌNH ĐỀ XUẤT VÀ THỰC NGHIỆM MODULE ĐỔI TRẢ

Trong thương mại điện tử, kiểm định chất lượng hàng hoàn trả thủ công tại kho thường kéo dài thời gian xử lý, tốn kém nhân lực và thiếu nhất quán giữa các kiểm định viên [1], [2]. Các nghiên cứu về logistics ngược khẳng định kiểm định thị giác tự động giúp chuẩn hóa phân hạng hư hỏng và rút ngắn chu kỳ hoàn tiền [1], [2], [3]. Tuy nhiên, đồ gốm sứ nghệ thuật vẽ tay khó kiểm định hơn nhiều so với linh kiện công nghiệp đồng nhất do bề mặt men bóng phản chiếu mạnh, thân bình tròn xoay gây thị sai phối cảnh và họa tiết vẽ tay giàu chi tiết dễ bị nhầm với vết nứt.

Chương này trình bày toàn diện phương pháp kỹ thuật, giao thức dữ liệu và kết quả thực nghiệm của **Module Đổi trả** (`ReferencePipeline`, mã nguồn `76d6cb2`) tích hợp vào sàn Gốm sứ Hữu Nhật (`gomsuhuunhat.io.vn`). Nghiên cứu định hình bài toán theo hướng **Phát hiện thay đổi theo cặp có dẫn hướng mẫu (Reference-Based Pairwise Change Detection)**, kết hợp căn chỉnh phi tuyến, chuẩn hóa quang học, động cơ đề xuất 8 luồng (bổ sung phổ sắc độ cực 360° không phụ thuộc tên màu), kiểm chứng nơ-ron kép trên `DINOv2` đóng băng, thuật toán Khử trùng lặp đa góc 3D và đánh giá đa tầng trên cả 3 bộ dữ liệu công khai lẫn thực tế di động.

---

## 3.1. Phát biểu bài toán và Kiến trúc tổng thể 5 tầng

### 3.1.1. Đặc thù bài toán đối chiếu cặp có dẫn hướng mẫu

Với mỗi mã sản phẩm $s \in \{\text{B1}, \dots, \text{B21}\}$, xưởng lưu trước **Hồ sơ vân tay chuẩn (`.pt`)** tại 4 góc trực giao $v \in \{\text{front}, \text{back}, \text{left}, \text{right}\}$ (Trước, Sau, Trái, Phải). Khi khách yêu cầu trả hàng, hệ thống thu 4 ảnh di động $I_{\text{ret}}^{(v)}$ và đối chiếu trực tiếp từng góc với ảnh chuẩn $I_{\text{ref}}^{(v)}$ của chính mã sản phẩm đó để trả về tập khuyết tật độc bản $\mathcal{D}_{\text{unique}}$ và mức tổn hại ước tính. So với phát hiện bất thường ảnh đơn, cách tiếp cận đối chiếu theo cặp giải quyết đồng thời bốn thách thức: (i) **họa tiết nghệ nhân đa dạng** (men trắng ô-liu `B21`, men đỏ cam `B14`, men vàng kim `B17`) không cần huấn luyện lại khi thêm mẫu mới; (ii) **phản xạ gương trên men bóng** và biến thiên chiếu sáng phòng; (iii) **thị sai mặt cong 3D** cùng dải "vành mù" vai trên khi chụp cầm tay lệch góc ngẩng; và (iv) **trùng lặp khuyết tật** nằm gần ranh giới $45^\circ$ giữa hai góc chụp kế tiếp.

### 3.1.2. Kiến trúc xử lý 5 tầng và cấu trúc trọng số

Để vận hành trên máy chủ CPU phổ thông mà không phụ thuộc GPU, `ReferencePipeline` được phân rã thành 5 tầng nối tiếp gắn kết với microservices sàn thương mại điện tử (Hình 3.1): Tầng 1 tách nền bằng `u2netp` [4] và loại trừ chân đế; Tầng 2 căn chỉnh hình học 2 giai đoạn, chuẩn hóa quang học và lọc lóa; Tầng 3 chạy song song nhánh sắc độ độc lập (Luồng 1A, 1B) và 6 luồng vi sai – hình thái học qua bộ trích xuất `DINOv2 ViT-S/14` đóng băng [5]; Tầng 4 hoàn thiện vùng lỗi và lọc viền bóng; Tầng 5 thực hiện Khử trùng lặp đa góc 3D và đồng bộ Webhook về `return-service`.

![Kiến trúc 5 tầng Module Đổi trả và tích hợp hệ thống](figures/hinh_3_1_kien_truc_5_tang.png)

*Hình 3.1: Kiến trúc tổng thể 5 tầng của Module Đổi trả (`ReferencePipeline`) và luồng tích hợp với sàn thương mại điện tử Gốm sứ Hữu Nhật.*

Toàn bộ đường ống sử dụng bốn tệp trọng số với tổng dung lượng `89,23 MB`, trong đó phần mô hình huấn luyện riêng chỉ chiếm `0,68 MB` (`113.768` tham số), như tổng hợp tại Bảng 3.1. Việc đóng băng hai mô hình nền tảng giúp giữ năng lực biểu diễn thị giác tổng quát, tránh quá khớp khi dữ liệu lỗi thực tế khan hiếm và phù hợp suy luận CPU.

*Bảng 3.1: Tổng hợp các thành phần trọng số mô hình sử dụng trong đường ống `ReferencePipeline`.*

| Thành phần mô hình | Vai trò trong hệ thống | Trạng thái trọng số | Tham số học thêm | Dung lượng |
| :--- | :--- | :--- | :---: | :---: |
| `u2netp` (ONNX) [4] | Tách nền thân bình ở Tầng 1 | Pretrained, đóng băng | $0$ | `4,36 MB` |
| `DINOv2 ViT-S/14` [5] | Trích xuất đặc trưng ngữ nghĩa (`384` chiều) | Pretrained, đóng băng | $0$ | `84,19 MB` |
| `SpatialPairwiseVerifier` | Cổng kiểm chứng không gian song ánh (`16×16`) | Huấn luyện mới (Dual-Regime) | `59.908` | `0,47 MB` |
| `CeramicDefectHead` (`CD-MLP`) | Mạng phân loại 4 lớp (`Normal/Crack/Chip/Stain`) | Huấn luyện mới | `53.860` | `0,21 MB` |
| **Tổng cộng** | **Toàn bộ đường ống suy luận CPU** | **2 đóng băng + 2 nhẹ** | **`113.768`** | **`89,23 MB`** |

---

## 3.2. Tầng 1 và Tầng 2: Hồ sơ mẫu, Tiền xử lý, Căn chỉnh và Lọc lóa

### 3.2.1. Đăng ký Hồ sơ vân tay chuẩn, Ghost Overlay và Tiền xử lý (`Tầng 1`)

Từng mã bình được chuẩn hóa định danh một-một qua `aiProductCode` (`B1–B21`) đồng bộ giữa cơ sở dữ liệu sản phẩm, thư mục ảnh tách nền sạch Cloudinary và máy chủ AI. Mỗi tệp **Hồ sơ vân tay chuẩn (`.pt`)** lưu sẵn ảnh mẫu $I_{\text{ref}} \in \mathbb{R}^{1024\times 1024\times 3}$, Đường bao silhouette $M_{\text{ref}}$ (đã tách chân đế gỗ) và bản đồ dung sai biên họa tiết (`edge_tolerance_map`), nạp tức thời qua bộ nhớ đệm LRU (`32` hồ sơ). Khi khách tạo yêu cầu trả hàng (`DRAFT_INSPECTING`), giao diện camera di động tự tải **Ghost Overlay** từ Cloudinary theo đúng góc và ràng buộc khung hiển thị theo `window.visualViewport.height` để tránh tràn màn hình iOS/Safari.

Ảnh trả về đi qua `core/preprocessor.py`: (i) tách nền bằng `u2netp` ONNX (`320×320` nội suy về gốc, ngưỡng $0,45$) thu $M_{\text{ret}}$; (ii) chuẩn hóa khung `1024×1024` kèm mặt nạ lóa bão hòa cảm biến (`ignore_mask`); và (iii) **loại trừ chân đế gỗ bất biến theo tỷ lệ** dựa trên trục cao độ chuẩn hóa theo đường bao mẫu sau căn chỉnh:

$$y_{\text{norm}}(y) = \operatorname{clip}\!\left(\frac{y - y_{\text{ref,top}}}{\max(10,\; h_{\text{ref}})}, 0, 1\right) \tag{3.1}$$

Các vùng tối sát đáy thỏa $\big(y_{\text{norm}}\ge 0,84 \land L^*_{\text{ret}}<160 \land L^*_{\text{ref}}\ge 195\big)$ hoặc $\big(y_{\text{norm}}\ge 0,93 \land L^*_{\text{ret}}<185 \land L^*_{\text{ref}}\ge 205\big)$ được giãn nở $9\times 9$ tạo mặt nạ $M_{\text{stand}}$, cắt kèm dải tiếp xúc đáy `10 px`.

### 3.2.2. Căn chỉnh hình học 2 giai đoạn, `Log-Retinex` và Cửa lọc phản xạ gương (`Tầng 2`)

Tầng 2 đưa cặp ảnh $(I_{\text{ref}}, I_{\text{ret}})$ về cùng hệ quy chiếu điểm ảnh và ánh sáng theo chuỗi ba bước nối tiếp như minh họa tại Hình 3.2.

![Luồng xử lý 3 bước của Tầng 2: Căn chỉnh hình học, Log-Retinex và Cửa lọc phản xạ gương](figures/hinh_3_2_tang2_can_chinh_quang_hoc.png)

*Hình 3.2: Luồng xử lý 3 bước của Tầng 2 gồm căn chỉnh toàn cục phân cấp, chuẩn hóa quang học `Log-Retinex` và khử thị sai `Farnebäck` kết hợp Cửa lọc phản xạ gương vật lý.*

1. **Bước 1 — Căn chỉnh toàn cục phân cấp (`SIFT + RANSAC`):** Trích tối đa `2.500` điểm SIFT [6], ghép cặp chéo $L_2$ và nâng cấp mô hình có ràng buộc vật lý `SIM4 → AFF6 → HOM8`: `SIM4` (`inliers` $\ge 12$, $|\theta|\le 25^\circ$, tỷ lệ $s\in[0,40; 1,65]$ khi `inliers` $\ge 30$); `AFF6` ($\det(A)>0$, $\sigma_1/\sigma_2\le 1,18$, `RMSE` giảm $\ge 15\%$); `HOM8` (lồi, $p_{\text{norm}}=\sqrt{H_{20}^2+H_{21}^2}<3,5\times 10^{-4}$, `RMSE` giảm $\ge 20\%$). Bình trơn thiếu SIFT chuyển sang `SILHOUETTE_FALLBACK` và đi qua Cổng chất lượng (`valid_inspect_mask` $<500\text{ px}$ hoặc $\text{IoU}_{\text{sil}}<0,60 \Rightarrow$ `NEEDS_REVIEW`).
2. **Bước 2 — Chuẩn hóa quang học `Log-Retinex` 8 tham số:** Dựa trên lý thuyết Retinex [7] và cân bằng trắng Von Kries, mô hình hồi quy bền vững `Huber IRLS` trên tối đa `4.000` điểm vùng hợp lệ $\Omega_{\text{valid}}$ (loại điểm $<15$ và $>245$) để khử đồng thời lệch nhiệt độ màu và độ dốc chiếu sáng nghiêng:
   $$\log\!\left(\frac{I_{\text{ret},c}(x,y)}{I_{\text{ref},c}^w(x,y)}\right) = \log(\alpha_c) + c_1 x_n + c_2 y_n + c_3 x_n^2 + c_4 x_n y_n + c_5 y_n^2, \quad c \in \{B, G, R\} \tag{3.2}$$
   Sau nghịch đảo thu $I_{\text{ret}}^{\text{phot}}$, hệ thống cân chỉnh trung vị và khoảng $p_{10}\text{–}p_{90}$ (khuếch đại chặn trong $[0,70; 1,45]$) theo từng kênh `CIELab`.
3. **Bước 3 — Dòng quang `Farnebäck` vi phôi và Cửa lọc phản xạ gương (`Glare Gate`):** Dòng quang dày đặc **Farnebäck** [8] ($\frac{1}{2}$ độ phân giải, 4 mức, cửa sổ `25 px`) khử thị sai mặt cong nhưng chịu 5 chốt chống hấp thụ lỗi: lọc thông thấp Gaussian $\sigma=21$ (triệt tần số lỗi $<35\text{ px}$), suy giảm về $0$ tại biên silhouette ($\sigma=11$) để bảo toàn nguyên trạng vết mẻ vành, chặn `tanh` ($u_{\max}=9,0\text{ px}$), chỉ nhận khi lỗi phân vị 85 giảm $\ge 8\%$, và thỏa **chứng chỉ vi phôi**:
   $$\min_{(x,y)\in \Omega_{\text{valid}}} \det\!\big(I + \nabla \tilde{\mathbf{u}}(x,y)\big) \ge 0,70 \tag{3.3}$$
   Song song đó, theo **Mô hình phản xạ lưỡng sắc Shafer** [9]:
   $$\mathbf{L}(\lambda) = m_b(\mathbf{n}, \mathbf{l})\,\mathbf{c}_b(\lambda) + m_s(\mathbf{n}, \mathbf{l}, \mathbf{v})\,\mathbf{c}_s(\lambda) \tag{3.4}$$
   vùng lóa đèn làm tăng độ sáng ($\Delta L^*>0$) kèm pha loãng độ bão hòa màu. Cửa lọc phản xạ gương loại bỏ ứng viên thuộc chế độ **lóa men trắng** ($\min\Delta L^*\ge 0,0$, $\max\Delta\text{Sobel}<190,0$, $\overline{\Delta C^*}<18,0$) hoặc **lóa họa tiết đậm** ($\min\Delta L^*\ge 10,0$, $\max\Delta\text{Sobel}<190,0$, $\overline{C^*_{\text{ret}}}<\overline{C^*_{\text{ref}}}-5,0$).

---

## 3.3. Tầng 3: Động cơ 8 luồng, Phổ cực 360° và Kiểm chứng `DINOv2`

### 3.3.1. Kiến trúc Động cơ đề xuất 8 luồng thực tế trong `core/pipeline.py`

Tầng 3 tách bạch hai tuyến xử lý độc lập (Hình 3.3): dị vật sắc độ ngoại lai (`Thread`, `Ribbon`, vết mực màu) đi riêng qua Luồng 1A và 1B mà không bị ép vào 4 lớp Softmax của `CD-MLP`, sau đó khử trùng lặp không gian (`NMS`) với 6 luồng đối chiếu vi sai – hình thái học (Luồng 2–6). Toàn bộ 8 luồng Tầng 3 và 1 luồng gieo mầm toàn cục Tầng 4 được đặc tả tại Bảng 3.2.

![Tầng 3: Động cơ đề xuất 8 luồng thực tế và Kiểm chứng nơ-ron song song](figures/hinh_3_3_tang3_8_luong_va_kiem_chung.png)

*Hình 3.3: Kiến trúc Tầng 3 gồm nhánh sắc độ ngoại lai độc lập (Luồng 1A, 1B) song song với 6 luồng đối chiếu vi sai đi qua `SpatialPairwiseVerifier` và Mạng phân loại `CD-MLP` 4 lớp.*

*Bảng 3.2: Đặc tả 8 luồng đề xuất ứng viên tại Tầng 3 và luồng gieo mầm toàn cục tại Tầng 4 trong `core/pipeline.py` (`76d6cb2`).*

| Tầng | Luồng | Định danh mã nguồn | Dạng lỗi mục tiêu | Cơ chế tín hiệu cốt lõi và điều kiện gác cổng |
| :---: | :---: | :--- | :--- | :--- |
| 3 | 1A | `STREAM_CHROMATIC_S1` | Sợi chỉ, ruy-băng Đỏ–Lam–Lơ | Trừ màu mẫu (dilate $31\times 31$) trên Đỏ, Lam, Lơ ($H\in[88;130]$); cờ bảo vệ bình men đỏ/lam. |
| 3 | **1B** | **`STREAM_CHROMATIC_GAMUT_OOD`** | **Sắc tố ngoại lai 360° (cả vành vai)** | **Đường bao phổ cực 360° $R_{\text{ref}}(\theta)$ trong CIELab + `MORPH_OPEN` + vòng tương phản $\Delta C_{\text{ring}}$.** |
| 3 | 2 | `STREAM_SIFT_DIFF` | Nứt, sứt mẻ, vết ố nội bộ | Tìm kiếm dung sai $K=7$, ngưỡng CFAR, miễn trừ phạt hoa văn `waive_stain`, sắc tố sáng Beer–Lambert. |
| 3 | 3 | `STREAM_BOUNDARY_CHIP` | Mẻ khuyết vành miệng & biên | Vùng khuyết đường bao $M_{\text{ref}}^w \setminus M_{\text{ret}}$ kèm góc vát mép mẻ và xác minh nơ-ron. |
| 3 | 4A | `STREAM_GLAZE_CRATER` | Hố sứt/mẻ tròn trên men trơn | Độ lệch chuẩn cục bộ + BlackHat $9\times 9$, lọc thị sai NCC ($\le 0,65$) và `SpatialPairwiseVerifier`. |
| 3 | 4B | `STREAM_GLAZE_HAIRLINE` | Nứt tóc mảnh trên men trơn | BlackHat + Sobel ngoài hoa văn; $A\ge 45\text{ px}$ và cổng DINOv2 ($P_{\text{pw}}(\text{Normal})\ge 0,70 \land \rho_{\text{mean}}<1,35 \Rightarrow$ loại). |
| 3 | 5 | `STREAM_DUALSCALE_SALIENT` | Nứt rõ & mẻ nhỏ mờ ở $K=7$ | Vi sai tinh $K=3$ trên lõi sạch, đồng thuận 3 cổng trực giao: quang học + NCC + Nơ-ron kép. |
| 3 | 6 | `STREAM_V10_DINOV2_PAIRWISE` | Lỗi tinh vi sót ở ngưỡng màu | Hợp nhất $K=3$ xếp hạng DINOv2 và cụm đỉnh lưới `32×32` (gồm vành `12%`), Dual-Regime + lọc trôi sáng mượt (`Stain`). |
| 4 | — | `STREAM_SE2_ELASTICA_GLOBAL` | Nứt dài mờ tương phản thấp | Gieo mầm toàn cục `Pillar 2B` trên trường gờ tối đa tỷ lệ nâng hướng không gian $SE(2)=\mathbb{R}^2\times S^1$. |

### 3.3.2. Luồng 1B: Bộ dò sắc độ ngoại lai toàn phổ cực 360° `CIELab` (`STREAM_CHROMATIC_GAMUT_OOD`)

Luồng 1A chỉ giám sát 3 dải Đỏ–Lam–Lơ (bỏ trống ~`75%` vòng màu như vàng, cam, xanh lá, lục ngọc $H\approx 80\text{–}85$, tím, hồng); đồng thời góc chụp ngẩng trên bình hình trứng làm $M_{\text{ref}}^w$ co nhỏ hơn $M_{\text{ret}}$ tại vai trên, tạo **vành mù** $M_{\text{ret}}\setminus M_{\text{ref}}^w$ nơi Luồng 2–6 bị tắt. Để bao phủ toàn phổ `360°` mà vẫn bảo toàn các bình men màu tự nhiên (`B14`, `B17`), hệ thống xây dựng **Đường bao phổ cực 360°** trong `CIELab` với vector $\mathbf{c}(p)=(a^*-128, b^*-128)^\top$, $C(p)=\|\mathbf{c}(p)\|_2$, chia $K=36$ cung góc ($\Delta\theta=10^\circ$) và giãn vòng cực đại $\pm 2$ cung ($\pm 20^\circ$):

$$R_{\text{ref}}^{\text{glob}}[k] = \max_{|d|\le 2} P_{99,5}\!\left\{C_{\text{ref}}(p) \mid \text{bin}(p) = (k+d)\bmod 36,\; n_{k+d} \ge N_{\text{glob}}\right\} \tag{3.5}$$

$$R_{\text{ref}}^{\text{dom}}[k] = \max_{|d|\le 2} P_{99,5}\!\left\{C_{\text{ref}}(p) \mid \text{bin}(p) = (k+d)\bmod 36,\; n_{k+d} \ge N_{\text{dom}}\right\} \tag{3.6}$$

với $N_{\text{glob}}=\max(40, 0,04\%|M_{\text{ref}}|)$ và $N_{\text{dom}}=\max(200, 2\%|M_{\text{ref}}|)$. Sau khi hiệu chuẩn lệch cân bằng trắng dư $\tilde{\mathbf{c}}_{\text{ret}}=\mathbf{c}_{\text{ret}}-\bar{\mathbf{c}}_{\text{shift}}$, độ vượt sắc độ ngoại lai là:

$$\Delta C_{\text{OOD}}(p) = \max\!\Big(0,\; \|\tilde{\mathbf{c}}_{\text{ret}}(p)\|_2 - R_{\text{eff}}(p)\Big) \tag{3.7}$$

dùng $R_{\text{eff}}=\max(R_{\text{ref}}^{\text{dom}}, \operatorname{dilate}_{31}(C_{\text{ref}}^w))$ trong vùng lõi khớp và $R_{\text{eff}}=R_{\text{ref}}^{\text{glob}}$ tại vành mù (Hình 3.4).

![Minh họa đường bao phổ cực 360° CIELab trên dữ liệu mẫu thật B21, B14, B17 và cơ chế cắt vật nền MORPH_OPEN](figures/hinh_3_4_pho_cuc_360_gamut_ood.png)

*Hình 3.4: (a) Đường bao phổ cực 360° $R_{\text{ref}}(\theta)$ trích từ Hồ sơ `.pt` thật của `B21`, `B14`, `B17`; (b) Cơ chế tách vành vai trên và cắt vật nền lọt tách nền bằng `MORPH_OPEN` kết hợp $\Delta C_{\text{ring}}$.*

Mỗi ứng viên $\mathcal{R}$ tạo từ hạt giống ($\Delta C_{\text{OOD}}\ge 15,0$, $S_{\text{HSV}}\ge 55$, $L^*<245$) phải qua ba chốt chống báo giả: (i) **Mở hình thái học thân bình thích nghi (`MORPH_OPEN`)** $M_{\text{body}}=\operatorname{open}(M_{\text{ret}}, D_{k_{\text{open}}})$ với $k_{\text{open}}=\operatorname{clip}(\lfloor 0,14\min(w_{\text{fg}}, h_{\text{fg}})\rfloor, 41, 111)$ co $21\times 21$ để cắt đứt vật nền lồi ra ngoài biên; (ii) **Tương phản vòng biên cục bộ** so với vành lân cận $\mathcal{N}(\mathcal{R})=(\operatorname{dilate}_{39}(\mathcal{R})\setminus\operatorname{dilate}_{11}(\mathcal{R}))\cap M_{\text{body,er21}}$:

$$\Delta C_{\text{ring}}(\mathcal{R}) = \left\|\operatorname{median}_{p\in\mathcal{R}_{\text{seed}}} \tilde{\mathbf{c}}_{\text{ret}}(p) - \operatorname{median}_{q\in\mathcal{N}(\mathcal{R})} \tilde{\mathbf{c}}_{\text{ret}}(q)\right\|_2 \tag{3.8}$$

(yêu cầu $\Delta C_{\text{ring}}\ge 16,0$ khi chạm lõi và $\ge 20,0$ kèm $A\ge 250\text{ px}$, độ sâu $\ge 35\text{ px}$, `ring_body_frac` $\ge 70\%$ khi nằm thuần trong vành mù); và (iii) loại đốm sáng đèn LED xuyên sứ ($A<250\text{ px} \land \overline{L^*}\ge 210$).

### 3.3.3. Tìm kiếm dung sai vi mô, ngưỡng `CFAR` và Kiểm chứng nơ-ron kép (`DINOv2`)

Các luồng vi sai hấp thụ sai số căn chỉnh dư $1\text{–}3\text{ px}$ bằng **Tìm kiếm dung sai vi mô đa tỷ lệ** ($K\in\{7, 3\}$) trong `CIELab`:

$$d_{E,K}(x,y) = \min_{|\Delta x|,\,|\Delta y| \le \lfloor K/2 \rfloor} \left\| \mathbf{L}_{\text{ret}}(x,y) - \mathbf{L}_{\text{ref}}^w(x+\Delta x,\, y+\Delta y) \right\|_2 \tag{3.9}$$

Ngưỡng Luồng 2 thích nghi theo sàn nhiễu `CFAR` trên vùng men trơn $\tau_{\Delta E,2}=\max(28,75, \min(40,0, 2,0\,\text{cfar\_p95\_de}))$, kèm chế độ **sắc tố sáng Beer–Lambert** cho vết bẩn vàng/cam ($\overline{\Delta C^*}\ge 34,0$, xác nhận sụp đổ song ánh DINOv2) và **bộ lọc trôi sáng mượt** riêng cho lớp `Stain` tại Luồng 6 ($\bar{d}_{\text{hi}}<0,16$, $\rho_{\text{mean}}<1,25$, $\text{bij}_{\text{in}}\ge 0,50$).

Ứng viên từ Luồng 2–6 đi qua `DINOv2 (ViT-S/14)` đóng băng [5] theo hướng phát hiện bất thường cấp patch của `AnomalyDINO` [10], kết hợp hai đầu học nhẹ:
- **Mạng phân loại `CD-MLP` (`53.860` tham số, `0,21 MB`):** Tính vi sai tuyệt đối $\Delta\mathbf{f}=|\mathbf{f}_{\text{ret}}-\mathbf{f}_{\text{ref}}|\in\mathbb{R}^{1024\times 384}$ trên lưới toàn ảnh `32×32`, gộp trọng số theo $d_E$ qua `384→128→32→4` (`LayerNorm`, `GELU`) xuất Softmax **đúng 4 lớp**: `Normal`, `Crack`, `Chip`, `Stain`.
- **Cổng kiểm chứng không gian song ánh (`SpatialPairwiseVerifier`, `59.908` tham số, `0,47 MB`):** Cắt vùng lân cận `2,5×` nội suy `224×224` trích cặp lưới `16×16×384`, tính 5 bản đồ tô-pô từ tương đồng Cosine $S_{ij}$: $D_{\text{dir}}$, $D_{\text{shift}}$ (chịu lệch `±1` token), khớp tương hỗ $M_{\text{mut}}$, phần dư $R_{\text{shift}}$ và **bản đồ song ánh cứng $B(i)$** (bán kính $r=3$: hoa văn xê dịch giữ $B=1$, khuyết tật thật làm sụp đổ $B=0$). Khối `DW-Sep Conv2d` (`198→64` kênh) phân loại 4 lớp và áp **Dự đoán bảo giác kép (`Dual-Regime Conformal Prediction`)** [11] chuyển ngưỡng tự động theo `sift_rmse`: studio ($\le 1,2\text{ px}$, $\tau_{\text{studio}}=0,0522$) và điện thoại ($>1,2\text{ px}$, $\tau_{\text{phone}}=0,12$).

Trên Luồng 2, xác suất hai đầu được hòa trộn tuyến tính trước bước hài hòa vật lý – nơ-ron:

$$\mathbf{P}_{\text{fused}} = 0,45\,\mathbf{P}_{\text{CD-MLP}} + 0,55\,\mathbf{P}_{\text{Pairwise}} \tag{3.10}$$

---

## 3.4. Tầng 4 và Tầng 5: Hoàn thiện vùng lỗi $SE(2)$, Khử trùng lặp 3D và Webhook

### 3.4.1. Hoàn thiện vùng lỗi (`Support Completion`) và Cổng lọc viền bóng silhouette

Chỉ chạy trên các hạt giống đã xác thực (bất biến báo giả trên ảnh sạch), Tầng 4 gồm: (i) **`Pillar 1A`** mở rộng trắc địa sắc độ ($\Delta H\le 15^\circ$, vươn tối đa `145 px`) cho Luồng 1A; và (ii) **`Pillar 2B`/`1B`** nâng trường đáp ứng gờ tối Hessian đa tỷ lệ ($\sigma\in\{1,5; 3,0; 5,5\}$) lên $K=8$ kênh hướng trong $SE(2)=\mathbb{R}^2\times S^1$:

$$R_{\text{net}}(x,y,k) = \max\!\Big(0,\; R_{\text{ret}}(x,y,k) - \alpha \max_{|k'-k|\le 1} \operatorname{dilate}_{r}(R_{\text{ref}}(\cdot, k'))\Big), \quad \alpha = 1,25 \tag{3.11}$$

Phép trừ chọn lọc theo hướng (3.11) triệt nét hoa văn cùng phương nhưng giữ nguyên vết nứt cắt chéo để gieo mầm và nối đuôi mượt Elastica. Tiếp theo, **Cổng lọc viền bóng silhouette** loại bỏ các dải bóng tách nền dọc mép ngoài (cạnh dài $\ge 90\text{ px}$, khoảng cách biên trung vị $\le 14\text{ px}$, vô sắc $\overline{C^*}<12,0$, song song biên $M_{\text{ret}}$), sau đó hợp nhất mảnh đồng lớp theo khoảng cách đường bao thực nhỏ nhất.

### 3.4.2. Thuật toán Khử trùng lặp đa góc 3D và Đồng bộ Webhook Idempotent

Sau kiểm định độc lập 4 góc, Tầng 5 thực thi **Khử trùng lặp đa góc 3D** (`deduplicate_cross_view_defects`, Hình 3.5) dựa trên tọa độ chuẩn hóa $(x_{\text{norm}}, y_{\text{norm}})\in[0;1]^2$.

![Sơ đồ hình học và quy tắc ghép cặp của thuật toán Khử trùng lặp đa góc 3D](figures/hinh_3_5_khu_trung_lap_3d.png)

*Hình 3.5: (a) Mặt cắt ngang 3D minh họa một khuyết tật tại vùng giáp ranh $45^\circ$; (b) Chuỗi 4 bước ràng buộc hình học, tương thích lớp và hàm chi phí tổng hợp.*

Hai phát hiện $(d_1, d_2)$ ở cặp góc liền kề (`Trước–Phải–Sau–Trái`) được gộp thành **một khuyết tật độc bản** khi thỏa đồng thời: đối mép $(x_{\text{norm},1}\ge 0,70 \land x_{\text{norm},2}\le 0,30)$ hoặc ngược lại; đồng cao độ $\Delta y\le 0,05$; tương thích lớp (cùng lớp hoặc $\{\text{crack}, \text{thread}\}$); và đạt hàm chi phí tổng hợp:

$$\text{Cost}(d_1, d_2) = 0,40\,D_{\text{pos}} + 0,35\,D_{\text{size}} + 0,25\,D_{\text{shape}} \le 0,38 \tag{3.12}$$

với $D_{\text{pos}}=\min(1, \Delta y/0,05)$, $D_{\text{size}}=|A_1-A_2|/\max(A_1,A_2)$, $D_{\text{shape}}=|\text{asp}_1-\text{asp}_2|/\max(\text{asp}_1,\text{asp}_2)$.

Cuối đường ống, hệ thống phân cấp phiên (`INTACT`, `DEFECTIVE`, `SEVERE_DAMAGE`, `NEEDS_REVIEW`), đẩy song song ảnh quản trị (`*_result.jpg`) và ảnh khoanh lỗi vuông cho khách hàng (`*_annotated.jpg`) lên Cloudinary, rồi gửi Webhook kèm khóa `x-ai-service-key` về `return-service`. Dịch vụ đặt khóa giao dịch PostgreSQL `pg_advisory_xact_lock(hashtext(returnId))` bảo đảm tính bất biến (`idempotent`), tự động chuyển phiếu từ `DRAFT_INSPECTING` sang `TICKET_SUBMITTED` và hiển thị bảng thống kê % hư hại, ước tính hoàn tiền theo đúng vai trò người dùng.

---

## 3.5. Bộ dữ liệu công khai và Kịch bản đối chuẩn thực tế

Để kiểm chứng cả năng lực tổng quát hóa độc lập miền lẫn độ bền thực tế trên gốm sứ vẽ tay, nghiên cứu xây dựng hai hệ thống dữ liệu theo giao thức **chống rò rỉ 3 lớp** (tách hoàn toàn sản phẩm/danh mục, tách phiên chụp, không dùng chung ảnh giữa tập huấn luyện và kiểm thử), tổng hợp tại Bảng 3.3.

*Bảng 3.3: Tổng hợp 3 bộ dữ liệu công khai (ghép cặp đối chiếu) và bộ dữ liệu gốm sứ Hữu Nhật sử dụng trong huấn luyện và đánh giá.*

| Nhóm dữ liệu | Nguồn & Quy mô | Giao thức ghép cặp / Điều kiện | Vai trò trong thực nghiệm |
| :--- | :--- | :--- | :--- |
| **3 bộ công khai** (`17` danh mục, `4.401` cặp) | **MVTec AD** [12] (`6` lớp), **VisA** [13] (`5` lớp), **MPDD** [14] (`6` lớp) | Ghép cặp *cross-instance* (Normal làm mẫu, Normal/Defective làm ảnh trả về); Train `2.464`, Val `540`, Held-out `1.397` (gồm **3 lớp chưa từng thấy**: `bottle`, `chewinggum`, `metal_plate`) | Đánh giá công bằng 5 phương pháp `M1–M5` và kiểm chứng chuyển giao *zero-synthetic* sang gốm sứ |
| **Gốm sứ `D1–D4`** (`20` mã bình Hữu Nhật) | `306` ảnh toàn khung (`D1–D4`) và `6.229` cặp kiểm định chuyển giao | **D1** chuẩn (`57` ảnh), **D2** lóa sáng (`57`), **D3** lệch sáng/màu (`57`), **D4** nghiêng góc (`135`) | Đánh giá chuyển giao *zero-synthetic*, cắt bỏ thành phần (Ablation) và đánh giá End-to-End |
| **Kiểm thử ứng suất đa sắc 360°** | `36` ca mô phỏng (`12` màu × `3` vùng) + `10` ca vành mù thuần trên mẫu chuẩn | Phủ đều 12 sắc độ quanh vòng màu trên 3 vị trí (Thân, Vành mù vai trên, Viền) có kiểm soát độ bão hòa | Đánh giá độ phủ phổ sắc độ 360° và tính bất biến báo giả cho Luồng 1B (`STREAM_CHROMATIC_GAMUT_OOD`) |

Cần lưu ý rõ về mặt phương pháp: `MVTec AD`, `VisA` và `MPDD` vốn được thiết kế cho bài toán phát hiện bất thường ảnh đơn; trong nghiên cứu này, chúng được chuyển hóa theo giao thức **ghép cặp chéo thể hiện (cross-instance reference pairing)** trong cùng danh mục để đo năng lực biểu diễn vi sai không gian của `SpatialPairwiseVerifier` và `CD-MLP`, đồng thời dùng riêng **3 danh mục hoàn toàn chưa xuất hiện trong tập huấn luyện** (`MVTec AD bottle`, `VisA chewinggum`, `MPDD metal_plate`) để kiểm chứng khả năng tổng quát hóa sang sản phẩm mới.

---

## 3.6. Kết quả thực nghiệm và So sánh mô hình

Toàn bộ thí nghiệm suy luận được thực hiện trên máy tính CPU đa nhân (không GPU, RAM `16 GB`).

### 3.6.1. So sánh 5 mô hình trên 3 bộ dữ liệu công khai và 3 danh mục chưa từng thấy

Để bảo đảm tính công bằng tuyệt đối, cả 5 phương pháp đối chiếu (`M1–M5`) đều được đánh giá trên **cùng một tập chia công khai** (`train = 2.464`, `val = 540`, `held-out = 1.397` cặp từ `MVTec AD + VisA + MPDD`). Bảng 3.4 và Hình 3.6 trình bày kết quả tổng hợp cùng độ tổng quát hóa trên **3 danh mục hoàn toàn chưa xuất hiện trong tập huấn luyện** (`MVTec AD bottle`, `VisA chewinggum`, `MPDD metal_plate`).

*Bảng 3.4: So sánh công bằng 5 phương pháp (`M1–M5`) trên 3 bộ dữ liệu công khai giữ lại (`n = 1.397`) và 3 danh mục hoàn toàn chưa từng thấy.*

| Phương pháp đối chiếu | Tổng hợp `n = 1.397` (AUROC / MF1) | FAR (`n = 1.397`) | Unseen `MVTec bottle` (`n=123`, MF1) | Unseen `VisA chewinggum` (`n=200`, MF1) | Unseen `MPDD metal_plate` (`n=97`, MF1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1` CIELAB $\Delta E$ (ngưỡng màu) | `0,6957` / `0,6492` | `24,06%` | `0,4106` | `0,5020` | `0,7133` |
| `M2` ResNet-50 Cosine | `0,7914` / `0,7096` | `25,69%` | `0,8435` | `0,7790` | `0,7830` |
| `M3` DINOv2 Direct Cosine | `0,7783` / `0,6943` | `43,89%` | `0,9349` | `0,7594` | `0,6930` |
| `M4` DINOv2 + `CD-MLP` | `0,9634` / `0,9060` | `7,11%` | `0,9019` | `0,8638` | `0,7914` |
| **`M5` DINOv2 + `SpatialPairwise`** | **`0,9955` / `0,9757`** | **`0,75%`** | **`0,9919`** | **`0,9850`** | **`0,9590`** |

![Biểu đồ so sánh 5 mô hình trên 3 bộ dữ liệu công khai giữ lại và 3 danh mục hoàn toàn chưa thấy](figures/hinh_3_6_so_sanh_mo_hinh_va_public.png)

*Hình 3.6: So sánh 5 phương pháp (`M1–M5`) trên cùng giao thức công khai: (a) AUROC và Macro F1 trên tổng hợp 3 bộ dữ liệu giữ lại (`n = 1.397`); (b) Macro F1 trên 3 danh mục hoàn toàn chưa từng thấy.*

Kết quả tại Bảng 3.4 và Hình 3.6 khẳng định hai nhận định cốt lõi: (i) khoảng cách điểm ảnh (`M1`) và khoảng cách Cosine trực tiếp trên đặc trưng CNN/ViT (`M2`, `M3`) dễ bị nhiễu bởi sai lệch vị trí nhỏ giữa hai thể hiện, dẫn tới tỷ lệ báo giả cao (`FAR = 24,06%–43,89%`); (ii) đầu học `CD-MLP` (`M4`) nâng `Macro F1` lên `0,9060`, nhưng chỉ khi bổ sung tương ứng song ánh tô-pô cục bộ trên lưới `16×16` ở `SpatialPairwiseVerifier` (`M5`), hệ thống mới đạt `AUROC = 0,9955`, `Macro F1 = 0,9757`, kéo `FAR` xuống **`0,75%`**, đồng thời tổng quát hóa bền vững sang cả 3 danh mục chưa từng thấy (`MVTec bottle` `0,9919`, `VisA chewinggum` `0,9850` với `FAR = 0,00%`, và `MPDD metal_plate` `0,9590` với `AUROC = 1,0000`).

### 3.6.2. Chuyển giao *Zero-Synthetic* từ Public sang Gốm sứ và Nghiên cứu Cắt bỏ (`306` ảnh `D1–D4`)

Để tách bạch đóng góp của dữ liệu công khai, *hard negative* gốm thực tế và từng tầng kiến trúc, Bảng 3.5 tổng hợp thí nghiệm chuyển giao *zero-synthetic* (`V13_PurePublic`: 100% mẫu lỗi lấy từ `MVTec AD + VisA`, không dùng lỗi tổng hợp) cùng nghiên cứu cắt bỏ (Ablation) toàn đường ống trên `306` ảnh `D1–D4`.

*Bảng 3.5: Kết quả chuyển giao Zero-Synthetic Public → Gốm sứ (`D1–D4`) và Nghiên cứu cắt bỏ (Ablation) toàn đường ống trên `306` ảnh `D1–D4`.*

| Nhóm thí nghiệm | Cấu hình thử nghiệm | Chỉ số chính (D1–D3 / D4 / Mean MF1) | Quan sát định lượng nổi bật |
| :--- | :--- | :---: | :--- |
| **Chuyển giao Public** (`0` lỗi tổng hợp) | `V13_PurePublic` (chỉ `MVTec + VisA`) | D2 AUROC `0,6820` (`FAR 40,33%`) | Nhạy với lóa men gốm khi chưa có mẫu âm thực tế; `D1 AUROC = 0,8790` (`FAR 12,19%`) |
| **Chuyển giao Public** (+ Hard Neg) | `V13_Public + CeramicCleanNeg` | D2 AUROC **`0,7981`** (`FAR 1,55%`) | **`D2 FAR` giảm `38,78` điểm phần trăm** (`40,33% → 1,55%`); `D1/D3/D4 FAR = 0,00%` |
| **Ablation 306 ảnh** (`D1–D4`) | Bỏ `SpatialPairwiseVerifier` | `0,7985` (D1) / — / **`0,7839`** | `Mean MF1` tụt mạnh **`−0,1763`**, khẳng định vai trò cốt lõi của cổng song ánh (`7,34 s/ảnh`) |
| **Ablation 306 ảnh** (`D1–D4`) | Bỏ dòng quang `Farnebäck` | `0,9734` / `0,9146` / `0,9587` | `D1 MeanIoU` giảm từ `0,6492` xuống `0,6342` do lệch thị sai mặt cong chưa bù hết |
| **Ablation 306 ảnh** (`D1–D4`) | Bỏ `Pillar 2B` (`SE(2)` toàn cục) | `0,9734` / `0,9176` / `0,9595` | `0` kích hoạt trên `306` ảnh chuẩn hóa `D1–D4`; giữ vai trò dự phòng cho nứt dài tương phản thấp trên nền hoa văn/nhiễu moiré (minh họa thực địa tại Chương 6) |
| **Pipeline hoàn chỉnh (`76d6cb2`)** | **Đủ 5 tầng + Luồng 1B 360°** | **`0,9734` / `0,9207` / `0,9602`** | **Luồng 1B đạt `13/13` TP, `0/306` FP**; `D1 MeanIoU = 0,6492`, `D4 MeanIoU = 0,4933` |

Thí nghiệm chuyển giao `V13_PurePublic` mang lại bằng chứng thực nghiệm rõ ràng về sự dịch chuyển miền: khi chỉ huấn luyện trên dữ liệu lỗi công nghiệp công khai (`MVTec AD + VisA`), mô hình dễ bị đánh lừa bởi phản xạ gương trên men gốm (`D2 AUROC = 0,6820`, `FAR = 40,33%`). Khi bổ sung duy nhất **ảnh bình gốm nguyên vẹn thực tế (*hard negative*)** mà vẫn giữ `0` mẫu lỗi tổng hợp, `D2 AUROC` tăng lên `0,7981`, `D2 FAR` giảm sâu từ `40,33%` xuống `1,55%` và `FAR` trên cả ba kịch bản `D1, D3, D4` cùng đạt `0,00%`.

### 3.6.3. Kiểm thử ứng suất Luồng 1B phổ cực 360° (`STREAM_CHROMATIC_GAMUT_OOD`)

Bảng 3.6 tổng hợp kết quả kiểm thử ứng suất có kiểm soát đối với cải tiến mới nhất `STREAM_CHROMATIC_GAMUT_OOD` (commit `76d6cb2`) nhằm đánh giá khả năng khép kín lỗ hổng 75% vòng màu và vùng vành mù vai trên mà không phát sinh cảnh báo giả.

*Bảng 3.6: Kết quả kiểm thử ứng suất đa sắc 360° và hồi quy trên tập `306` ảnh `D1–D4` trước và sau khi tích hợp Luồng 1B.*

| Kịch bản kiểm thử ứng suất | Quy mô & Thiết lập | Trước Luồng 1B | Sau Luồng 1B (`76d6cb2`) | Ghi nhận kỹ thuật |
| :--- | :--- | :---: | :---: | :--- |
| **Đa sắc 12 màu × 3 vùng** | `36` ca phủ đều vòng `360°` (Thân, Vành mù, Viền) | `26/36` (Vành mù: `2/12`) | **`34/36` (Vành mù: `10/12`)** | **`0` FP mới**; chỉ sót 2 ca nâu/đen vô sắc ngoài $M_{\text{ref}}^w$ (giới hạn vật lý) |
| **Vành mù vai trên thuần túy** | `10` vết sắc tố nhỏ nằm hoàn toàn ngoài $M_{\text{ref}}^w$ | `0/10` | **`9/10`** | **`0` FP** nhờ cắt biên `MORPH_OPEN` và tương phản vòng $\Delta C_{\text{ring}}\ge 20,0$ |
| **Hồi quy toàn bộ `D1–D4`** | `306` ảnh phân tầng (gồm lóa sáng `D2`, lệch màu `D3`, nghiêng `D4`) | `Mean MF1 = 0,9595` | **`Mean MF1 = 0,9602`** | **Luồng 1B đạt `13/13` TP và `0/306` FP**, nâng `D4 MF1` từ `0,9176 → 0,9207` |

Các kết quả kiểm thử ứng suất khẳng định đường bao phổ cực 360° giúp mở rộng độ phủ màu tại vùng vành mù vai trên từ `2/12` lên `10/12` trong khi duy trì tuyệt đối `0` cảnh báo giả mới trên toàn bộ `306` ảnh `D1–D4`. Kết quả kiểm thử triển khai thực địa trên các phiên chụp điện thoại người dùng cuối (bao gồm ảnh khoanh vùng thực tế, khử trùng lặp đa góc 3D và luồng đồng bộ giao diện sàn) được trình bày trực tiếp tại **Chương 6**.

### 3.6.4. Thảo luận giới hạn kỹ thuật và hướng cải tiến

Từ kết quả định lượng, bốn giới hạn kỹ thuật được ghi nhận thẳng thắn: (i) **độ nhạy góc nghiêng lớn (`D4`)** tuy đạt `Macro F1 = 0,9207` nhưng `Box-IoU` giảm còn `0,4933` (vết mẻ nhỏ chỉ `0,3449`) do suy giảm phối cảnh; (ii) **vết bẩn vô sắc ở vành mù vai trên** (nâu nhạt, đen nằm hoàn toàn ngoài $M_{\text{ref}}^w$) về mặt vật lý không thể phân biệt với nét mực vẽ tay nếu góc chụp quá dốc — cần khắc phục từ khâu dẫn hướng **Ghost Overlay** yêu cầu chụp ngang tầm mắt; (iii) **chi phí CPU của `DINOv2` FP32** chiếm `~68,6%` thời gian xử lý mỗi ảnh (`~13 s/ảnh` cho đường ống đầy đủ trên CPU 4 luồng), có thể tăng tốc `2–3×` trong tương lai bằng lượng tử hóa `INT8`/ONNX `DINOv2`; và (iv) **ngưỡng kích hoạt `Pillar 2B`** có `0` lần kích hoạt trên tập chuẩn `D1–D4` nhưng hữu ích trên ảnh chụp cầm tay có nhiễu moiré, có thể chuyển sang cơ chế kích hoạt có điều kiện để giảm thời gian chạy trên ảnh sạch.

---

## 3.7. Kết chương

Chương 3 đã thiết kế và kiểm chứng thực nghiệm hoàn chỉnh **Module Đổi trả** (`ReferencePipeline`, `76d6cb2`) theo kiến trúc 5 tầng đối chiếu cặp có dẫn hướng mẫu. Kết quả định lượng khẳng định hiệu quả đồng bộ của kiến trúc: `SpatialPairwiseVerifier` đạt `AUROC = 0,9955` và `Macro F1 = 0,9757` (`FAR = 0,75%`) trên `1.397` cặp giữ lại của 3 bộ dữ liệu công khai (`MVTec AD`, `VisA`, `MPDD`) cùng `Macro F1 = 0,9590–0,9919` trên 3 danh mục hoàn toàn chưa thấy; bổ sung *hard negative* gốm thực tế hạ mạnh `FAR` dưới lóa sáng `D2` từ `40,33%` xuống `1,55%`; toàn đường ống 8 luồng đạt `Mean Macro F1 = 0,9602` trên `306` ảnh `D1–D4`, nâng độ phủ màu tại vành mù vai trên từ `2/12` lên `10/12` (`0` FP mới) và vận hành ổn định trên CPU với phần trọng số huấn luyện riêng chỉ `0,68 MB`.

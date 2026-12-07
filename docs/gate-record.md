# Biên bản rà đồ án / Thesis review record

Biên bản ghi cảnh báo và quyết định của sinh viên. Đây không phải xác nhận duyệt nộp; quyền quyết định thuộc giảng viên và hội đồng.
This record lists warnings and the student's decisions. It is not an approval; decisions belong to the advisor and committee.

Mỗi lần rà thêm một mục "Lần rà" mới ở dưới, giữ các lần trước. / Each review adds a new "Review run" section below, keeping the earlier ones.

## Lần rà / Review run

- Ngày / Date: 2026-12-03
- Commit: `6450e7d` (lưu ý: working tree hiện có các tệp mới chưa commit: `.thesis/`, `docs/Chuong_3_Mo_hinh_de_xuat.docx`, `docs/ai-log.md`, `docs/figures.md`, `docs/figures/generated/`, `docs/figures/real_sessions/`, `docs/figures/src/`, `docs/sign-off.md`, `docs/terms.md`, `evidence/`)
- Phạm vi / Scope: toàn văn / full ☐ — một phần / partial ☑: Chỉ Chương 3 (`docs/Chuong_3_Mo_hinh_de_xuat.docx`), đối chiếu với `evidence/claims.csv`, `evidence/v12_post_pillar2b_d1_d4_report.json`, `evidence/recent_sessions_post_halo_report.json`, `docs/chuong_4_thuc_nghiem_va_danh_gia.md`, `docs/ai-log.md`, `docs/sign-off.md`, `docs/terms.md`, `docs/figures.md`, `core/pipeline.py`, `core/classifier.py`, `core/preprocessor.py`, `core/matcher.py`, `docs/figures/src/generate_chapter3_figures.py`.
- Phép kiểm toàn văn không chạy vì phạm vi / Whole-thesis checks not run because of the scope:
  - Không kiểm tra được Tóm tắt (Abstract), Lời mở đầu/Mục tiêu, Tổng quan nghiên cứu, Kết luận (Conclusion) và bảng đối chiếu từng câu Tóm tắt–Kết luận (Gate 2).
  - Không kiểm tra được tính thống nhất thuật ngữ, số liệu, bảng viết tắt và tài liệu tham khảo xuyên suốt toàn bộ các chương (Gate 1, Gate 3, Gate 5).
  - Không có tệp PDF (`pdf: ""` trong `.thesis/config.json`) nên bỏ qua các phép kiểm cấp trang: số trang tổng, đánh số trang La Mã/Ả Rập, trang bìa, phần đầu đồ án, bố cục ngắt trang thực tế khi in 100% (Gate 4). Cần mở `docs/Chuong_3_Mo_hinh_de_xuat.docx` trực tiếp trong Microsoft Word để kiểm tra hiển thị.
  - Không thực hiện tra cứu trực tuyến để xác minh trích dẫn bên ngoài (bốn vị trí trích dẫn trong Chương 3 hiện vẫn đang là `[MISSING]`).
- Thay đổi từ lần rà trước / Changes since the previous review: Lần rà độc lập đầu tiên (chưa có lần rà trước đó).
- Trường và căn cứ trình bày / School and format basis: Học viện Công nghệ Bưu chính Viễn thông (PTIT) — Khoa Công nghệ thông tin 1. **Căn cứ theo hồ sơ cộng đồng cho PTIT (`.thesis/profile.md`, trạng thái `community`), không phải quy định chính thức của Học viện.** Mọi quy định của Khoa hoặc giảng viên hướng dẫn có hiệu lực cao hơn hồ sơ này.
- Loại đồ án, ngôn ngữ / Thesis type, language: Đồ án nghiên cứu (`research`), Tiếng Việt (`vi`).
- Phiên rà / Review session: phiên mới / new session ☑ — cùng phiên với lúc viết, chỉ là tự kiểm / same session as drafting, a self-check only ☐

### Tóm tắt số lượng cảnh báo mở / Open warning counts

| Gate | `high` | `medium` | `low` | Tổng / Total |
|---|---:|---:|---:|---:|
| Gate 1 — Trung thực / Honesty | 8 | 3 | 1 | 12 |
| Gate 2 — Logic | 0 | 3 | 0 | 3 |
| Gate 3 — Bố cục / Structure | 0 | 1 | 1 | 2 |
| Gate 4 — Trình bày / Format | 0 | 2 | 2 | 4 |
| Gate 5 — Văn phong / Style | 0 | 1 | 3 | 4 |
| **Tổng cộng / Total** | **8** | **10** | **7** | **25** |

### Chuỗi lập luận (Gate 2 — Đồ án nghiên cứu, phạm vi Chương 3) / Logic chain (partial scope)

*Lưu ý: Vì phạm vi chỉ gồm Chương 3, cột Câu hỏi nghiên cứu và Kết luận toàn đồ án chưa có trong văn bản được rà.*

| Câu hỏi / Bài toán trong Chương 3 | Phương pháp | Thực nghiệm | Kết quả | Thảo luận | Kết luận | Cùng độ mạnh? |
|---|---|---|---|---|---|---|
| Kiểm định tự động bình gốm hoàn trả qua ảnh di động (4 thách thức tại Mục 3.1, không huấn luyện lại theo mẫu bình mới) | Kiến trúc 5 tầng (3.1–3.6): `u2netp`, Log-Retinex + SIFT/Farneback, đề xuất đa luồng + `SpatialPairwiseVerifier` + `CD-MLP`, Pillar 1A/2B/1B + Halo Gate, Khử trùng lặp 3D | Cấp 1: 5 mô hình M1–M5 trên D1–D5 (patch); Cấp 2: Ablation 306 ảnh D1–D4, 57 ảnh Box-IoU D1, 9 phiên thực tế | M5 dẫn đầu cấp patch (Acc D1 80,9%, FAR D2 28,7%); Pipeline đầy đủ đạt MeanMF1 0,9595 (D1–D4), D1 crack IoU 0,7416, 0 FP trên phiên sạch được báo cáo | Nêu 3 giới hạn (Mục 3.7.5): D4 nghiêng góc, phạm vi Pillar 1A/2B, tải CPU 68,6% của DINOv2 | Chưa có (`[MISSING]` tại P101; chưa có Chương Kết luận) | Chưa hoàn chỉnh: (1) Pillar 2B có `total_triggers = 0` trên 306 ảnh D1–D4 nhưng gộp chung vào mốc tăng F1/IoU; (2) Bảng 3.6 so sánh chéo patch (D1–D5) với end-to-end (D1–D4) và chưa nêu D4 IoU (`0,4933`); (3) Chưa luận giải đánh đổi chi phí 46,7% CPU của Pillar 2B. |

*Bảng đối chiếu từng câu Tóm tắt và Kết luận (Gate 2): Không chạy do phạm vi rà một phần (chỉ Chương 3).*

## Cảnh báo / Warnings

| # | Gate | Mức / Severity | Vị trí / Location | Nội dung / Finding | Nguồn / Source | Quyết định của sinh viên / Student's decision |
|---|---|---|---|---|---|---|
| 1 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P009` | Còn đánh dấu thiếu trích dẫn: `[MISSING: trích dẫn nguồn chính thức của mô hình U2-Net/u2netp và thư viện rembg]`. Cần bổ sung trích dẫn chính thức (Qin et al., 2020 và nguồn thư viện `rembg`) vào văn bản và danh mục tài liệu tham khảo. | `[Script]` | |
| 2 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P011` | Còn đánh dấu thiếu trích dẫn: `[MISSING: trích dẫn bài báo gốc DINOv2 (Oquab et al.)]`. Cần bổ sung trích dẫn đầy đủ. | `[Script]` | |
| 3 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P032` | Còn đánh dấu thiếu trích dẫn: `[MISSING: trích dẫn bài báo gốc SIFT (Lowe, 2004)]`. Cần bổ sung trích dẫn đầy đủ. | `[Script]` | |
| 4 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P033` | Còn đánh dấu thiếu trích dẫn: `[MISSING: trích dẫn bài báo Farneback (2003)]`. Cần bổ sung trích dẫn đầy đủ. | `[Script]` | |
| 5 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P101` | Còn đánh dấu thiếu nội dung cuối chương: `[MISSING: Đánh giá tổng kết và nhận định riêng của tác giả về mức độ đáp ứng mục tiêu của Chương 3...]`. Sinh viên cần tự viết phần tổng kết chương theo lập luận của mình. | `[Script]` | |
| 6 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.2 (P040), Hình 3.4` (`docs/figures/src/generate_chapter3_figures.py:112-119`) | Bảng 3.2 liệt kê hai định danh mã nguồn `STREAM_DARK_RIDGE` (Luồng 5) và `STREAM_OUTER_FOREIGN` (Luồng 6), nhưng hai định danh này **không có trong `core/pipeline.py`**. Mã nguồn thực tế định nghĩa 7 luồng tại Tầng 3 (`STREAM_CHROMATIC_S1`, `STREAM_SIFT_DIFF`, `STREAM_BOUNDARY_CHIP`, `STREAM_GLAZE_CRATER`, `STREAM_GLAZE_HAIRLINE`, `STREAM_DUALSCALE_SALIENT`, `STREAM_V10_DINOV2_PAIRWISE`) và 1 luồng tại Tầng 4 (`STREAM_SE2_ELASTICA_GLOBAL`). Cần đối chiếu lại `core/pipeline.py` để sửa đúng tên và số lượng luồng trong văn bản, Bảng 3.2 và Hình 3.4. | `[Agent]` | |
| 7 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.5 (P073)` vs `docs/chuong_4_thuc_nghiem_va_danh_gia.md:39-43` | Mâu thuẫn trực tiếp với chính tệp nguồn được trỏ từ `evidence/claims.csv:2-22`: Bảng 3.5 ghi `M3` là `CLIP (ViT-B/16) + Linear Head` (`2.052` tham số học) và `M2` có `8.196` tham số học, trong khi `docs/chuong_4_thuc_nghiem_va_danh_gia.md:40-41` ghi `M3` là `Zero-shot Cosine Prompt` (`86.2M`) và `M2` là `25.5M`. Ngoài ra, `claims.csv:2-22` đang trỏ tới một tệp bản thảo Markdown thay vì tệp JSON/nhật ký chạy thực nghiệm gốc. Cần kiểm tra mã benchmark M1–M5, lưu kết quả gốc vào `evidence/` và thống nhất số liệu. | `[Agent]` | |
| 8 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.6 (P080), Hình 3.8, P086–P088` | Nhiều số liệu định lượng trong Chương 3 chưa có trong `evidence/claims.csv` và không tìm thấy tệp bằng chứng gốc trong `evidence/`: mốc `V12 Dual-Regime (trước Pillar)` (`0,9525`; `0,6981`; `0,6614`); `D1 crack MeanIoU = 0,7218` và `D1 stain MeanIoU = 0,6682` của `V12 + Pillar 1A/1B v3` (`v12_post_pillar2b_d1_d4_report.json` không chứa `mean_iou` cho `baseline_dual_regime`); `0/24 FP` trên 6 phiên sạch; `0/20 FP` trên tập holdout; `6/6` ca kiểm thử đối kháng (`S1–S4, S6, S7`); `148,6 ms` nhánh SE(2); và tệp log đo CPU gốc cho `6103.5 / 8900.8 ms` (`68,6%`) và `4153.2 / 8900.8 ms` (`46,7%`). Cần bổ sung tệp bằng chứng gốc vào `evidence/` và đăng ký đầy đủ vào `evidence/claims.csv`. | `[Agent]` | |
| 9 | 1 (Honesty) | `medium` | `evidence/claims.csv:2-41` | Cả 40/40 dòng số liệu trong `evidence/claims.csv` đều bỏ trống cột ngày kiểm chứng (`verified`). Sinh viên cần tự chạy lại hoặc đối chiếu từng số liệu với nguồn gốc và điền ngày xác nhận. | `[Script]` | |
| 10 | 1 (Honesty) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P044, Bảng 3.3` | Kích thước tệp trọng số (`4,7 MB` cho `u2netp`, `84,2 MB` cho `DINOv2 ViT-S/14`, `0,21 MB` cho `CD-MLP`) chưa được đăng ký trong `evidence/claims.csv` và chưa có nguồn đo kích thước tệp thực tế. (Ghi chú: số tham số `53.860` của `CD-MLP` đã được xác minh khớp với `CeramicDefectHead().count_parameters()` trong `core/classifier.py`.) | `[Script]` | |
| 11 | 1 (Honesty) | `medium` | `docs/ai-log.md:8-9` | Cột cuối "Giữ, sửa, kiểm tra gì / What I kept, changed, verified" của cả 2 dòng nhật ký AI đang để trống. Sinh viên cần tự ghi rõ phần mình đã kiểm tra, giữ lại hoặc chỉnh sửa. | `[Agent]` | |
| 12 | 1 (Honesty) | `low` | `docs/sign-off.md:16-17` | Chưa có dòng xác nhận nào của sinh viên trong `docs/sign-off.md`. Cần tự đọc, đối chiếu số liệu và tự ký trước khi gộp nhánh, gửi giảng viên hoặc chốt phiên bản (cảnh báo sẽ ở mức `medium` khi chốt bản nộp). | `[Script]` | |
| 13 | 2 (Logic) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P085, P087, Bảng 3.6` | P087 ghi `"0 lần kích hoạt giả của Pillar 2B trên cả 306 ảnh D1–D4"`, nhưng `evidence/v12_post_pillar2b_d1_d4_report.json#se2_global_audit` cho thấy `total_triggers = 0` (`0 TP, 0 FP` — tức Pillar 2B không kích hoạt lần nào trên cả 306 ảnh). Gợi ý diễn đạt rõ: trên 306 ảnh D1–D4, Pillar 2B có `0` lần kích hoạt (không phát sinh báo giả, đồng thời mức giảm 1 FP trên D4 đến từ Cổng lọc viền bóng silhouette), còn khả năng bắt lỗi của Pillar 2B được minh chứng trên phiên thực tế `e5a41425`. | `[Agent]` | |
| 14 | 2 (Logic) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.6 (P080), P086` | Bảng 3.6 đặt `M5 đơn lẻ (cấp patch, D1–D5)` chung cột `MeanMF1 (D1–D4)` với các phiên bản end-to-end (khác đơn vị đánh giá và phạm vi kịch bản), đồng thời chỉ đưa Box-IoU của `D1` lên bảng mà không nêu `D4 MeanIoU = 0,4933` (`chip = 0,3449`) dù tệp `v12_post_pillar2b_d1_d4_report.json` có đầy đủ. Nên ghi chú rõ khác biệt đơn vị cho hàng M5 và bổ sung `D4 MeanIoU` (hoặc `overall_mean_iou_all = 0,5784`) để đánh giá cân đối. | `[Agent]` | |
| 15 | 2 (Logic) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Mục 3.7.5 (P097–P100)` | Phản biện mạnh nhất hội đồng có thể đặt ra chưa được trả lời: Pillar 2B chiếm tới `46,7%` tổng thời gian CPU trên ảnh có lỗi (`P088`) nhưng có `0` lần kích hoạt trên toàn bộ 306 ảnh đối chuẩn D1–D4 và mới có 1 ca minh họa (`e5a41425`). Mục 3.7.5 nên bổ sung lập luận đánh đổi chi phí/lợi ích của Pillar 2B hoặc đề xuất cơ chế kích hoạt có điều kiện/cấu hình tắt mở. | `[Agent]` | |
| 16 | 3 (Structure) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P001, Mục 3.7 (P068–P101)` | Đồ án khai báo loại `research` và đã có bản thảo `docs/chuong_4_thuc_nghiem_va_danh_gia.md`, nhưng Chương 3 đang gộp cả Phương pháp (`3.1–3.6`) và Thực nghiệm & Đánh giá (`3.7`, lặp lại bảng đối chuẩn M1–M5 của Chương 4). Cần thống nhất ranh giới giữa Chương 3 và Chương 4 để tránh trùng lặp cấu trúc toàn đồ án. | `[Agent]` | |
| 17 | 3 (Structure) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.3 (P045), Bảng 3.4 (P059)` | Bảng 3.3 và Bảng 3.4 được giới thiệu trước bảng nhưng thiếu câu nhận xét/diễn giải ngắn ngay sau bảng trước khi chuyển sang mục mới (`3.6` và `3.6.3`). | `[Agent]` | |
| 18 | 4 (Format) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx (word/styles.xml)` | `w:docDefaults` trong tệp Word vẫn để cỡ chữ mặc định `11 pt` (`w:sz w:val="22"`), trong khi hồ sơ cộng đồng PTIT đặt `13 pt`. Dù style `Normal` đã đặt `13 pt`, nên đồng bộ `docDefaults` về `Times New Roman 13 pt` để tránh các phần tử kế thừa bị lệch cỡ. | `[Script]` | |
| 19 | 4 (Format) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P001, P003–P096 (18 tiêu đề)` | Toàn bộ tiêu đề chương và 17 đề mục (`3.1` đến `3.7.5`) đều dùng style `Normal` chỉnh tay thay vì style `Heading 1 / Heading 2 / Heading 3`. Word sẽ không thể tự động tạo hoặc cập nhật Mục lục (TOC) từ tệp này. | `[Agent]` | |
| 20 | 4 (Format) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Hình 3.4, Hình 3.7, Hình 3.8` (`docs/figures/src/generate_chapter3_figures.py:121, 182, 190, 224, 228`) | Một số nhãn chữ trong 3 hình có cỡ thiết kế `7,2–7,8 pt` (khi in ở bề rộng `15,0–15,5 cm` còn khoảng `7,0–7,3 pt`), nhỏ hơn mức tối thiểu `8,0 pt` đã quy ước tại `docs/figures.md`. Nên tăng lên `>= 8,5 pt` để đảm bảo dễ đọc khi in. | `[Agent]` | |
| 21 | 4 (Format) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Hình 3.2, Hình 3.6` | Hai hình tĩnh `docs/figures/benchmark_scenarios_showcase.png` và `docs/figures/cross_view_dedup_proof.png` không có mã nguồn dựng lại hoặc mô tả nguồn gốc trong `docs/figures.md`. | `[Agent]` | |
| 22 | 5 (Style) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P011, P015, P018, P049, P056, P077, Bảng 3.3, Bảng 3.7, Hình 3.1, Hình 3.3` | Không nhất quán thuật ngữ so với `docs/terms.md`: dùng `3D Dedup` trong Bảng 3.7 (nằm trong cột "Không dùng", cần đổi thành `Khử trùng lặp đa góc 3D`); xen kẽ `bộ kiểm chứng` (`P011, P077`) với `cổng kiểm chứng` (`P036, P038, P043, P079`); dùng `hồ sơ sản phẩm` (`Hình 3.3`) và `hồ sơ vân tay sản phẩm` (`P015`) thay cho `Hồ sơ vân tay chuẩn (.pt)`; dùng `Cổng lọc viền silhouette` (`Hình 3.1`) thay cho `Cổng lọc viền bóng silhouette`; xen kẽ `đường bao bình` (`P049, P056`) với `đường bao silhouette`. | `[Agent]` | |
| 23 | 5 (Style) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P004, P011, P056, P063, P088, P100` (35 đoạn) | Nhiều đoạn có câu quá dài khó đọc thành tiếng (ví dụ `P004` ~108 từ, `P056` ~85 từ). Nên tách bớt mệnh đề thành 2 câu ngắn để tăng độ rõ. | `[Script]` | |
| 24 | 5 (Style) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx` (toàn chương) | Dấu gạch ngang dài (`—`) xuất hiện dày đặc: `23` lần trong `5.191` từ (`P002, P009–P013, P048, P055, P057, P071, P078, P101`, Bảng 3.7). Nên thay bớt bằng dấu hai chấm, dấu phẩy hoặc tách câu. | `[Script]` | |
| 25 | 5 (Style) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P009–P013, P018, P032–P034, P055–P057, P080, P085–P088, Hình 3.3` | Khuôn mẫu gạch đầu dòng kết hợp tiêu đề đậm + dấu `—` lặp lại ở hầu hết các mục; một số tên nội bộ mã nguồn/phiên bản (`V12 Dual-Regime`, `Pillar 1A / 1B v3`, `S1–S4, S6, S7`, `ignore_ratio`, `common_vase`) xuất hiện mà chưa giải thích rõ cho người đọc ngoài nhóm phát triển. | `[Agent]` | |

Cột cuối do sinh viên tự viết. / The student writes the last column.

## Kết quả máy kiểm / Script findings

<!-- script-findings:start -->
Ngày chạy: 2026-12-03 · Commit: 6450e7d · Trường: Học viện Công nghệ Bưu chính Viễn thông (PTIT)
Gate đã chạy: honesty, logic, structure, format, style

Kết quả máy chỉ là ứng viên để đọc lại, không phải kết luận. / Script findings are candidates, not verdicts.

Tổng: 131 (cao 5, vừa 88, thấp 38)

### Trung thực / Honesty: 95
- [Script] [high] `docs/Chuong_3_Mo_hinh_de_xuat.docx:10`: Còn đánh dấu thiếu dữ liệu (MISSING/TODO): - Tầng 1 (Tiền xử lý và tách nền): Tách thân bình khỏi nền bằng mô hìn
- [Script] [high] `docs/Chuong_3_Mo_hinh_de_xuat.docx:12`: Còn đánh dấu thiếu dữ liệu (MISSING/TODO): - Tầng 3 (Đề xuất 7 luồng và kiểm chứng DINOv2): Kết hợp bảy luồng phá
- [Script] [high] `docs/Chuong_3_Mo_hinh_de_xuat.docx:57`: Còn đánh dấu thiếu dữ liệu (MISSING/TODO): - Căn chỉnh toàn cục bằng SIFT và RANSAC phân cấp: Trích xuất điểm đặc
- [Script] [high] `docs/Chuong_3_Mo_hinh_de_xuat.docx:58`: Còn đánh dấu thiếu dữ liệu (MISSING/TODO): - Tinh chỉnh cục bộ bằng dòng quang Farneback: Trên thân bình hình trụ
- [Script] [high] `docs/Chuong_3_Mo_hinh_de_xuat.docx:306`: Còn đánh dấu thiếu dữ liệu (MISSING/TODO): [MISSING: Đánh giá tổng kết và nhận định riêng của tác giả về mức độ đ
- [Script] [medium] `evidence/claims.csv:2`: Số liệu 'model-size-u2netp' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:3`: Số liệu 'model-size-dinov2' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:4`: Số liệu 'model-size-pairwise-verifier' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:5`: Số liệu 'model-size-cdmlp' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:6`: Số liệu 'model-size-total-four' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:7`: Số liệu 'model-size-trained-two' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:8`: Số liệu 'm1-acc-d1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:9`: Số liệu 'm1-acc-d2-d5' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:10`: Số liệu 'm1-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:11`: Số liệu 'm1-far-d2' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:12`: Số liệu 'm2-trainable-params' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:13`: Số liệu 'm2-acc-d1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:14`: Số liệu 'm2-acc-d2-d5' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:15`: Số liệu 'm2-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:16`: Số liệu 'm2-far-d2' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:17`: Số liệu 'm2-weights-mb' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:18`: Số liệu 'm3-trainable-params' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:19`: Số liệu 'm3-acc-d1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:20`: Số liệu 'm3-acc-d2-d5' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:21`: Số liệu 'm3-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:22`: Số liệu 'm3-far-d2' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:23`: Số liệu 'm3-weights-mb' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:24`: Số liệu 'm4-acc-d1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:25`: Số liệu 'm4-acc-d2-d5' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:26`: Số liệu 'm4-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:27`: Số liệu 'm4-far-d2' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:28`: Số liệu 'm4-weights-mb' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:29`: Số liệu 'patch-support-per-scenario' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:30`: Số liệu 'm5-trainable-params' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:31`: Số liệu 'm5-acc-d1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:32`: Số liệu 'm5-acc-d2-d5' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:33`: Số liệu 'm5-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:34`: Số liệu 'm5-far-d2' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:35`: Số liệu 'd1-d4-total-images' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:36`: Số liệu 'base-d1-d3-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:37`: Số liệu 'base-d4-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:38`: Số liệu 'base-mean-mf1-d1-d4' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:39`: Số liệu 'd1-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:40`: Số liệu 'd2-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:41`: Số liệu 'd3-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:42`: Số liệu 'd4-macro-f1' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:43`: Số liệu 'mean-mf1-d1-d4' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:44`: Số liệu 'd1-mean-iou-all' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:45`: Số liệu 'd1-crack-mean-iou' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:46`: Số liệu 'd1-stain-mean-iou' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:47`: Số liệu 'd1-chip-mean-iou' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:48`: Số liệu 'd4-mean-iou-all' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:49`: Số liệu 'd4-crack-mean-iou' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:50`: Số liệu 'd4-stain-mean-iou' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:51`: Số liệu 'd4-chip-mean-iou' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:52`: Số liệu 'pillar2b-d1-d4-total-triggers' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:53`: Số liệu 'd1-d4-mean-latency-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:54`: Số liệu 'd1-d4-p95-latency-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:55`: Số liệu 'session-02b2aaa6-elapsed-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:56`: Số liệu 'session-b4b3df28-elapsed-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:57`: Số liệu 'session-b4b3df28-dedup' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:58`: Số liệu 'session-b85d5279-elapsed-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:59`: Số liệu 'session-e5a41425-elapsed-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:60`: Số liệu 'session-b710fcbb-elapsed-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:61`: Số liệu 'session-b710fcbb-total-defects' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:62`: Số liệu 'session-82281fcd-elapsed-s' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:63`: Số liệu 'cpu-dinov2-share-defect' chưa ghi ngày kiểm chứng.
- [Script] [medium] `evidence/claims.csv:64`: Số liệu 'cpu-pillar2b-share-defect' chưa ghi ngày kiểm chứng.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:101`: Số đo '53.860' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:126`: Số đo '53.860' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:129`: Số đo '16 GB' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:166`: Số đo '3.1' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:168`: Số đo '3.1' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:169`: Số đo '0,70' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:169`: Số đo '0,30' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:169`: Số đo '0,05' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:169`: Số đo '3.2' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:170`: Số đo '0,40' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:170`: Số đo '0,35' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:170`: Số đo '0,25' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:170`: Số đo '0,38' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:171`: Số đo '3.2' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:172`: Số đo '3.2' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:172`: Số đo '0,05' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:172`: Số đo '0,38' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:178`: Số đo '16 GB' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:200`: Số đo '8.196' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:208`: Số đo '2.052' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:224`: Số đo '53.860' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:259`: Số đo '1,0000' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:259`: Số đo '0,9730' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:259`: Số đo '0,9474' chưa có trong sổ số liệu; cần nguồn.
- [Script] [medium] `docs/Chuong_3_Mo_hinh_de_xuat.docx:262`: Số đo '6,10 giây' chưa có trong sổ số liệu; cần nguồn.
- [Script] [low] `docs/sign-off.md`: Chưa có dòng xác nhận của sinh viên; cần tự đọc và tự ký trước khi gộp, gửi giảng viên hoặc chốt một phiên bản.
- [Script] [low] `docs/gate-record.md`: Lần rà gần nhất có thể chỉ rà một phần (toàn văn / full ☐ — một phần / partial ☑: Chỉ Chương 3 (`docs/Chuong_3_Mo_hinh_d); các phép kiểm toàn văn như Tóm tắt, Kết luận, thuật ngữ giữa các chương chưa chạy.

### Logic: 0

### Bố cục / Structure: 0

### Trình bày / Format: 0

### Văn phong / Style: 36
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:2`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:5`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:6`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:9`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:12`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:17`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:19`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:21`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:51`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:57`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:58`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:59`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:61`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:100`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:101`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:132`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:134`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:138`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:139`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:140`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:141`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:166`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:169`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:172`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:178`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:180`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:233`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:235`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:259`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:261`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:262`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:264`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:299`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:302`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:303`: Đoạn có câu rất dài; kiểm tra độ rõ.
- [Script] [low] `docs/Chuong_3_Mo_hinh_de_xuat.docx:305`: Đoạn có câu rất dài; kiểm tra độ rõ.
<!-- script-findings:end -->


---

## Lần rà / Review run (Lần 2 / Run 2)

- Ngày / Date: 2026-12-03
- Commit: `6450e7d` (working tree vẫn còn các tệp chưa commit đã cập nhật sau Lần rà 1: `docs/Chuong_3_Mo_hinh_de_xuat.docx`, `docs/figures/generated/`, `docs/figures/src/generate_chapter3_figures.py`, `docs/figures.md`, `docs/ai-log.md`, `evidence/claims.csv`, `evidence/model_sizes.txt`, `evidence/cpu_stage_profile_02b2aaa6_b710fcbb.log`, `evidence/v12_dual_d1_d4_audit_report.json`)
- Phạm vi / Scope: toàn văn / full ☐ — một phần / partial ☑: Chỉ Chương 3 (`docs/Chuong_3_Mo_hinh_de_xuat.docx`), đối chiếu trực tiếp với `evidence/claims.csv`, `evidence/v12_post_pillar2b_d1_d4_report.json`, `evidence/v12_dual_d1_d4_audit_report.json`, `evidence/recent_sessions_post_halo_report.json`, `evidence/model_sizes.txt`, `evidence/cpu_stage_profile_02b2aaa6_b710fcbb.log`, `benchmarks/results/m1..m5_*_benchmark_results.json`, `benchmarks/results/master_table_3_6_3.md`, `core/pipeline.py`, `docs/figures/src/generate_chapter3_figures.py`, `docs/figures/generated/*.png`, `docs/terms.md`, `docs/figures.md`, `docs/ai-log.md`, `docs/sign-off.md`.
- Phép kiểm toàn văn không chạy vì phạm vi / Whole-thesis checks not run because of the scope:
  - Không kiểm tra được Tóm tắt (Abstract), Lời mở đầu/Mục tiêu, Tổng quan nghiên cứu, Kết luận (Conclusion) và bảng đối chiếu từng câu Tóm tắt–Kết luận (Gate 2).
  - Không kiểm tra được tính thống nhất thuật ngữ, số liệu, bảng viết tắt và tài liệu tham khảo xuyên suốt toàn bộ các chương (Gate 1, Gate 3, Gate 5).
  - Không có tệp PDF (`pdf: ""` trong `.thesis/config.json`) nên bỏ qua các phép kiểm cấp trang: số trang tổng, đánh số trang La Mã/Ả Rập, trang bìa, phần đầu đồ án, bố cục ngắt trang thực tế khi in 100% (Gate 4). Cần mở `docs/Chuong_3_Mo_hinh_de_xuat.docx` trực tiếp trong Microsoft Word để kiểm tra hiển thị.
  - Không thực hiện tra cứu trực tuyến để xác minh trích dẫn bên ngoài (bốn vị trí trích dẫn trong Chương 3 hiện vẫn là `[MISSING]`).
- Thay đổi từ lần rà trước / Changes since the previous review:
  - **Đã khắc phục (13 cảnh báo từ Lần rà 1):**
    - Gate 1: Đồng bộ đúng 7 luồng Tầng 3 theo `core/pipeline.py` (xóa `STREAM_DARK_RIDGE`/`STREAM_OUTER_FOREIGN`); loại bỏ các số liệu không có nguồn ở Bảng 3.6/P086–P088 và lưu bổ sung log đo CPU (`evidence/cpu_stage_profile_02b2aaa6_b710fcbb.log`) cùng kích thước tệp trọng số (`evidence/model_sizes.txt`) vào `evidence/claims.csv`.
    - Gate 2: Diễn đạt rõ `Pillar 2B` có `0` lần kích hoạt trên 306 ảnh D1–D4 (còn mức giảm 1 FP trên D4 đến từ Cổng lọc viền bóng silhouette); tách M5 cấp patch khỏi Bảng 3.6 và bổ sung `D4 MeanIoU = 0,4933`; bổ sung luận giải đánh đổi chi phí 46,7% CPU của Pillar 2B tại Mục 3.7.5 (`P102`).
    - Gate 3: Bổ sung câu nhận xét ngay sau Bảng 3.3 (`P048`) và Bảng 3.4 (`P063`).
    - Gate 4: Đồng bộ `w:docDefaults` về `Times New Roman 13 pt` (`w:sz w:val="26"`); chuyển toàn bộ 18 tiêu đề sang `Heading 1/2/3`; tăng cỡ chữ thiết kế hình lên `>= 8,5 pt`; bổ sung nguồn gốc hai hình tĩnh Hình 3.2 và Hình 3.6 vào `docs/figures.md`.
    - Gate 5: Thống nhất thuật ngữ theo `docs/terms.md` (hết `3D Dedup`, `bộ kiểm chứng`, `hồ sơ sản phẩm`, `đường bao bình`); giảm dấu `—` từ `23` xuống `3`; loại bỏ các tên biến/phiên bản nội bộ chưa giải thích.
  - **Phát hiện mới khi mở kiểm chứng sâu tệp nguồn JSON và ảnh kết xuất:**
    - Gate 1 & Gate 2: Mâu thuẫn trực tiếp giữa `benchmarks/results/m5_proposed_cdmlp_benchmark_results.json` (và Hình 3.7 vẽ từ tệp này: `Acc D1 = 45,7%`, `Macro F1 = 44,9%`, `FAR D2 = 56,8%`) với Bảng 3.5 / P080 / `claims.csv:30-33` (`80,9%`, `0,5917`, `28,7%`); mâu thuẫn số lượng mẫu cấp patch ở Bảng 3.1 (`720` / `960`) so với `support = 912`/kịch bản trong cả 5 tệp JSON M1–M5; và điều kiện so sánh M5 (`+ Glare Gate`) với M1–M4 chưa tách riêng ablation.
    - Gate 4: Hình 3.4 (`hinh_3_3_de_xuat_6_luong_va_kiem_chung.png`) sau khi chia 2 hàng để tăng cỡ chữ bị 4 mũi tên từ hàng trên cắt ngang qua chữ của hàng dưới (`Luồng 5–7`) và chụm chồng đầu mũi tên.
- Trường và căn cứ trình bày / School and format basis: Học viện Công nghệ Bưu chính Viễn thông (PTIT) — Khoa Công nghệ thông tin 1. **Căn cứ theo hồ sơ cộng đồng cho PTIT (`.thesis/profile.md`, trạng thái `community`), không phải quy định chính thức của Học viện.** Mọi quy định của Khoa hoặc giảng viên hướng dẫn có hiệu lực cao hơn hồ sơ này.
- Loại đồ án, ngôn ngữ / Thesis type, language: Đồ án nghiên cứu (`research`), Tiếng Việt (`vi`).
- Phiên rà / Review session: phiên mới / new session ☑ — cùng phiên với lúc viết, chỉ là tự kiểm / same session as drafting, a self-check only ☐

### Tóm tắt số lượng cảnh báo mở / Open warning counts (Lần 2 vs Lần 1)

| Gate | Lần 1 (`high / medium / low`) | Lần 2 (`high`) | Lần 2 (`medium`) | Lần 2 (`low`) | Tổng Lần 2 / Total |
|---|---:|---:|---:|---:|---:|
| Gate 1 — Trung thực / Honesty | `8 / 3 / 1` (12) | 7 | 2 | 1 | 10 |
| Gate 2 — Logic | `0 / 3 / 0` (3) | 1 | 1 | 0 | 2 |
| Gate 3 — Bố cục / Structure | `0 / 1 / 1` (2) | 0 | 1 | 0 | 1 |
| Gate 4 — Trình bày / Format | `0 / 2 / 2` (4) | 0 | 0 | 1 | 1 |
| Gate 5 — Văn phong / Style | `0 / 1 / 3` (4) | 0 | 0 | 2 | 2 |
| **Tổng cộng / Total** | **`8 / 10 / 7` (25)** | **8** | **4** | **4** | **16** |

### Chuỗi lập luận (Gate 2 — Đồ án nghiên cứu, phạm vi Chương 3) / Logic chain (partial scope)

*Lưu ý: Vì phạm vi chỉ gồm Chương 3, cột Câu hỏi nghiên cứu và Kết luận toàn đồ án chưa có trong văn bản được rà.*

| Câu hỏi / Bài toán trong Chương 3 | Phương pháp | Thực nghiệm | Kết quả | Thảo luận | Kết luận | Cùng độ mạnh? |
|---|---|---|---|---|---|---|
| Kiểm định tự động bình gốm hoàn trả qua ảnh di động (4 thách thức tại Mục 3.1, không huấn luyện lại theo mẫu bình mới) | Kiến trúc 5 tầng (3.1–3.6): `u2netp`, Log-Retinex + SIFT/Farneback, 7 luồng + `SpatialPairwiseVerifier` + `CD-MLP`, Pillar 1A/2B/1B + Cổng lọc viền bóng silhouette, Khử trùng lặp đa góc 3D | Cấp 1: 5 mô hình M1–M5 cấp patch (D1–D5); Cấp 2: 306 ảnh D1–D4 (nền vs hoàn chỉnh), 9 phiên di động thực tế, đo phân bổ CPU | Cấp 2 nhất quán: MeanMF1 `0,9595` (D1–D3 `0,9734`, D4 `0,9176`), D1 IoU `0,6492`, D4 IoU `0,4933`, 0 FP trên 3 phiên sạch. Cấp 1 (M5) **đang mâu thuẫn** giữa Bảng 3.5 (`80,9%` / `0,5917` / `28,7%`) và Hình 3.7 (`45,7%` / `44,9%` / `56,8%`). | Nêu đủ 4 giới hạn tại Mục 3.7.5 (kể cả D4 IoU và đánh đổi 46,7% CPU của Pillar 2B) | Chưa có (`[MISSING]` tại P105; chưa có Chương Kết luận) | Chưa hoàn chỉnh ở Cấp 1: (1) Hình 3.7 mâu thuẫn trực tiếp với Bảng 3.5 và P080 về M5; (2) M5 gộp `+ Glare Gate` khi so với M1–M4 mà chưa tách ablation phần đóng góp của `CD-MLP` vs `Glare Gate`. |

*Bảng đối chiếu từng câu Tóm tắt và Kết luận (Gate 2): Không chạy do phạm vi rà một phần (chỉ Chương 3).*

## Cảnh báo / Warnings (Lần 2 / Run 2)

| # | Gate | Mức / Severity | Vị trí / Location | Nội dung / Finding | Nguồn / Source | Quyết định của sinh viên / Student's decision |
|---|---|---|---|---|---|---|
| 1 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P010` | Còn đánh dấu thiếu trích dẫn (từ Lần 1): `[MISSING: trích dẫn nguồn chính thức của mô hình U2-Net/u2netp và thư viện rembg]`. Cần sinh viên tự kiểm chứng và bổ sung trích dẫn chính thức (Qin et al., 2020 và nguồn `rembg`). | `[Script]` | |
| 2 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P012` | Còn đánh dấu thiếu trích dẫn (từ Lần 1): `[MISSING: trích dẫn bài báo gốc DINOv2 (Oquab et al.)]`. | `[Script]` | |
| 3 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P033` | Còn đánh dấu thiếu trích dẫn (từ Lần 1): `[MISSING: trích dẫn bài báo gốc SIFT (Lowe, 2004)]`. | `[Script]` | |
| 4 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P034` | Còn đánh dấu thiếu trích dẫn (từ Lần 1): `[MISSING: trích dẫn bài báo Farneback (2003)]`. | `[Script]` | |
| 5 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P105` | Còn đánh dấu thiếu nội dung tổng kết chương (từ Lần 1): `[MISSING: Đánh giá tổng kết và nhận định riêng của tác giả về mức độ đáp ứng mục tiêu của Chương 3...]`. Chỉ sinh viên tự viết. | `[Script]` | |
| 6 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.5 (P076), Hình 3.7 (P079), P080`; `evidence/claims.csv:30-33`; `benchmarks/results/m5_proposed_cdmlp_benchmark_results.json` | Số liệu M5 trong `evidence/claims.csv:30,33` trỏ tới `m5_proposed_cdmlp_benchmark_results.json` nhưng **mâu thuẫn trực tiếp với chính tệp JSON này**: Bảng 3.5 và P080 ghi M5 đạt `Acc D1 = 80,9%`, `Acc D2–D5 = 56,3%`, `Macro F1 = 0,5917`, `FAR D2 = 28,7%` (lấy từ `master_table_3_6_3.md`, ngày 2026-11-06), trong khi tệp `m5_proposed_cdmlp_benchmark_results.json` (ngày 2026-11-15) ghi `Acc D1 = 45,7%` (`0.4572`), `Acc D2–D5 = 45,3%`, `Macro F1 = 0,4486`, `FAR D2 = 56,8%`. Hơn nữa, Hình 3.7 (`hinh_3_5_doi_chuan_m1_m5.png`) được vẽ trực tiếp từ JSON nên hiển thị `45,7 / 44,9 / 56,8`, trái ngược hẳn Bảng 3.5. Cần chạy lại đúng kịch bản benchmark M5 (nếu có Glare Gate thì lưu JSON riêng và rõ cấu hình), đồng bộ lại Bảng 3.5, Hình 3.7, P080 và `claims.csv`. | `[Agent]` | |
| 7 | 1 (Honesty) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.1 (P022)` vs `benchmarks/results/m1..m5_*_benchmark_results.json` | Bảng 3.1 ghi số mẫu cấp patch là `720` (D1) và `960` (D2–D5) và chưa đăng ký vào `evidence/claims.csv`, trong khi cả 5 tệp JSON đối chuẩn M1–M5 đều có tổng `support = 912` patch cho mỗi kịch bản (`456 Normal + 152 Crack + 152 Chip + 152 Stain`). Cần đối chiếu lại nguồn sinh dữ liệu benchmark để sửa đúng số mẫu đánh giá hoặc giải thích rõ sự khác biệt giữa tập tổng và tập kiểm thử, rồi đăng ký vào `claims.csv`. | `[Agent]` | |
| 8 | 1 (Honesty) | `medium` | `evidence/claims.csv:2-63` | Cả `62/62` dòng số liệu trong `evidence/claims.csv` vẫn để trống cột ngày kiểm chứng (`verified`) (từ Lần 1). Chỉ sinh viên tự chạy lại/đối chiếu và điền ngày xác nhận. | `[Script]` | |
| 9 | 1 (Honesty) | `medium` | `docs/ai-log.md:8-10` | Cả `3/3` dòng nhật ký AI vẫn để trống cột cuối "Giữ, sửa, kiểm tra gì / What I kept, changed, verified" (từ Lần 1). Chỉ sinh viên tự viết. | `[Agent]` | |
| 10 | 1 (Honesty) | `low` | `docs/sign-off.md:16-17` | Chưa có dòng xác nhận của sinh viên trong `docs/sign-off.md` (từ Lần 1; sẽ ở mức `medium` khi chốt bản nộp). Chỉ sinh viên tự ký. | `[Script]` | |
| 11 | 2 (Logic) | `high` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.5 (P076), Hình 3.7 (P079), P080` | Mâu thuẫn nội tại giữa văn bản/bảng và biểu đồ làm gãy mạch lập luận chuyển từ Cấp độ 1 sang Cấp độ 2: P080 kết luận M5 vượt trội nhất ở cấp patch (`Acc D1 = 80,9%`, `Macro F1 = 0,5917`, `FAR D2 = 28,7%`), nhưng Hình 3.7 ngay phía trên lại cho thấy M5 có `Acc D1 = 45,7%` (thấp nhất trong 5 mô hình) và `Macro F1 = 44,9%` (thấp hơn M2 `48,4%`). Cần thống nhất dữ liệu nguồn M5 trước khi giữ lập luận ở P080. | `[Agent]` | |
| 12 | 2 (Logic) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Bảng 3.5 (P076), P080` | Phản biện mạnh nhất hội đồng có thể đặt ra ở Cấp độ 1: Bảng 3.5 gắn thêm `+ Glare Gate` cho riêng M5 (trong khi M1–M4 không có) rồi dùng `FAR D2 = 28,7%` để chứng minh ưu thế của M5. Khi chưa tách riêng hàng đối chứng `DINOv2 + CD-MLP` (không `Glare Gate`), chưa thể phân định mức giảm báo động giả do `CD-MLP` hay do bộ lọc lóa vật lý `Glare Gate`. Gợi ý bổ sung hàng ablation không có `Glare Gate` hoặc nêu rõ giới hạn so sánh này ngay tại P080. | `[Agent]` | |
| 13 | 3 (Structure) | `medium` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P001, Mục 3.7 (P071–P105)` vs `docs/chuong_4_thuc_nghiem_va_danh_gia.md` | Còn mở từ Lần 1: Đồ án loại `research` vẫn tồn tại bản thảo `docs/chuong_4_thuc_nghiem_va_danh_gia.md` trong khi Chương 3 gộp cả Phương pháp (`3.1–3.6`) và Thực nghiệm & Đánh giá (`3.7`). Sinh viên cần quyết định ranh giới chương cho toàn đồ án (chuyển 3.7 sang Chương 4 hoặc gộp hẳn và loại bỏ trùng lặp ở Chương 4). | `[Agent]` | |
| 14 | 4 (Format) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:Hình 3.4 (P039)` (`docs/figures/generated/hinh_3_3_de_xuat_6_luong_va_kiem_chung.png`, `docs/figures/src/generate_chapter3_figures.py:120-132`) | Sau khi chia 7 luồng thành 2 hàng để tăng cỡ chữ lên `8,5 pt`, 4 mũi tên chéo từ hàng trên (`Luồng 1–4`) cắt thẳng qua các hộp chữ hàng dưới (đặc biệt đè lên chữ của `Luồng 6`) và cả 7 đầu mũi tên chụm đè lên nhau tại một điểm. Gợi ý nối qua một thanh ngang gom luồng (collector bus) hoặc chỉnh đường mũi tên đi vào khe trống giữa các hộp. | `[Agent]` | |
| 15 | 5 (Style) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P005, P017, P051, P053, P058, P066, P073, P080, P082, P091, P102` (36 đoạn) | Còn mở từ Lần 1: Một số đoạn vẫn còn câu dài nhiều mệnh đề khó đọc thành tiếng (ví dụ `P058` 133 từ, `P073` 134 từ, `P080` 117 từ, `P066` 112 từ, `P102` 104 từ). Nên tách bớt thành 2 câu ngắn gọn. | `[Script]` | |
| 16 | 5 (Style) | `low` | `docs/Chuong_3_Mo_hinh_de_xuat.docx:P057, P090, Bảng 3.4, Bảng 3.7` | Dùng xen kẽ từ tiếng Anh `seed` (`"không cần seed"`) với từ tiếng Việt `"mầm"` ngay trong cùng một bảng (`Bảng 3.4`: `"Cần mầm màu..."` vs `"Không cần seed"`). Gợi ý đổi thống nhất thành `"không cần mầm ban đầu"` như đã dùng ở `P098`. | `[Agent]` | |

Cột cuối do sinh viên tự viết. / The student writes the last column.

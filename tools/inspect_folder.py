"""
tools/inspect_folder.py
=======================
Công cụ kiểm định tự động toàn bộ thư mục ảnh khuyết tật gốm sứ (AI DINOv2 + CD-MLP).
Hỗ trợ:
1. Kéo thả thư mục hoặc nhập đường dẫn thư mục qua dòng lệnh / tương tác.
2. Tự động nhận diện Chế độ Đa góc (Multi-view Session: truoc, phai, sau, trai) 
   kèm Thuật toán Khử trùng lặp đa góc 3D (Mục 3.8 Luận văn).
3. Tự động nhận diện Chế độ Hàng loạt (Batch Image Mode) cho các ảnh đơn lẻ.
4. Tự động xác định mã bình (B1..B21) qua tên thư mục / tên file / DINOv2 Cosine Similarity.
5. Xuất ảnh đã khoanh vùng và biên bản báo cáo trực tiếp vào thư mục: <folder>/ket_qua_kiem_dinh/
"""

import os
import sys
import re
import cv2
import json
import time
import shutil
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any

# Đảm bảo in tiếng Việt chuẩn trên Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Thêm thư mục gốc dự án vào sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import PROFILES_DIR, UPLOADS_DIR
from core.pipeline import ReferencePipeline, resolve_profile_id, deduplicate_cross_view_defects

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

VIEW_KEYWORDS = {
    "truoc": ["truoc", "front", "01_front", "mat_truoc"],
    "phai":  ["phai", "right", "04_right", "mat_phai"],
    "sau":   ["sau", "back", "02_back", "mat_sau"],
    "trai":  ["trai", "left", "03_left", "mat_trai"]
}


def clean_path_input(raw: str) -> str:
    """Làm sạch chuỗi đường dẫn khi người dùng kéo thả trên Windows."""
    p = raw.strip()
    if p.startswith('&'):
        p = p[1:].strip()
    p = p.strip('"').strip("'").strip()
    if p.startswith('file:///'):
        p = p[8:]
    return os.path.abspath(p)


def match_view_name(filename: str) -> Optional[str]:
    """Phát hiện xem tên file có tương ứng với góc chụp nào không."""
    name_lower = os.path.splitext(filename)[0].lower()
    for view, kws in VIEW_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"(?:^|[_\-\s]){re.escape(kw)}(?:$|[_\-\s])", name_lower) or kw == name_lower:
                return view
    return None


def infer_product_id(folder_path: str, filenames: List[str]) -> Optional[str]:
    """Dò tìm mã sản phẩm chuẩn (B1, B2, ..., B21) từ tên thư mục hoặc tên file."""
    # 1. Thử từ tên thư mục
    base_folder = os.path.basename(folder_path)
    m = re.search(r"\b(B\d+)\b", base_folder, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 2. Thử từ tên file
    for fn in filenames:
        m2 = re.search(r"\b(B\d+)\b", fn, re.IGNORECASE)
        if m2:
            return m2.group(1).upper()

    return None


class FolderInspector:
    def __init__(self, profiles_dir: str = PROFILES_DIR):
        print("=" * 72)
        print("     HỆ THỐNG TỰ ĐỘNG SOI KHUYẾT TẬT GỐM SỨ (AI DINOv2 + CD-MLP)     ")
        print("=" * 72)
        print("[1/2] Đang khởi tạo mô hình DINOv2 và bộ lọc quang học...")
        self.pipeline = ReferencePipeline(profiles_dir=profiles_dir)

        print("[2/2] Đang nạp danh mục hồ sơ chuẩn vân tay sản phẩm...")
        self.profiles = {}
        self.ref_vectors = {}
        if os.path.isdir(profiles_dir):
            for f in os.listdir(profiles_dir):
                if f.endswith("_profile.pt"):
                    p_id = f.replace("_profile.pt", "")
                    p_path = os.path.join(profiles_dir, f)
                    try:
                        data = torch.load(p_path, map_location="cpu", weights_only=False)
                        self.profiles[p_id] = data
                        vec = data["dino_features"][0].mean(dim=0)
                        vec = vec / (vec.norm() + 1e-8)
                        self.ref_vectors[p_id] = vec
                    except Exception:
                        pass
        print(f">> Nạp thành công {len(self.profiles)} hồ sơ chuẩn đối chiếu.")
        print("=" * 72 + "\n")

    def identify_product_from_image(self, img_bgr: np.ndarray) -> Tuple[str, float]:
        """Tự động nhận diện loại bình gốm qua DINOv2 cosine similarity."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_AREA)
        t_img = self.pipeline.transform(resized).unsqueeze(0).to(self.pipeline.device)

        with torch.no_grad():
            f = self.pipeline.backbone.get_intermediate_layers(t_img, n=1)[0].squeeze(0)
            q_vec = f.mean(dim=0)
            q_vec = q_vec / (q_vec.norm() + 1e-8)

        best_id = "B1_01_front"
        best_sim = -1.0

        for p_id, ref_vec in self.ref_vectors.items():
            sim = (q_vec @ ref_vec).item()
            if sim > best_sim:
                best_sim = sim
                best_id = p_id

        # Tách mã base (B1 từ B1_01_front)
        base_id = best_id.split("_")[0] if "_" in best_id else best_id
        return base_id, best_sim

    def inspect_folder(self, folder_path: str, product_id: Optional[str] = None):
        """Tiến hành kiểm tra toàn bộ ảnh trong thư mục."""
        folder_path = clean_path_input(folder_path)
        if os.path.isfile(folder_path):
            ext = os.path.splitext(folder_path)[1].lower()
            if ext in VALID_IMAGE_EXTS:
                print(f"[*] Nhận diện: Bạn đã chọn một file ảnh đơn lẻ ({os.path.basename(folder_path)}).")
                print(f"[*] Hệ thống sẽ tự động quét toàn bộ thư mục chứa ảnh này:")
                print(f"    -> {os.path.dirname(folder_path)}")
                folder_path = os.path.dirname(folder_path)
            else:
                print(f"\n[LỖI] File được chọn không phải là định dạng ảnh hợp lệ: {folder_path}\n")
                return

        if not os.path.isdir(folder_path):
            print(f"\n[LỖI] Đường dẫn không tồn tại hoặc không phải là thư mục: {folder_path}\n")
            return

        all_files = [f for f in os.listdir(folder_path) 
                     if os.path.splitext(f)[1].lower() in VALID_IMAGE_EXTS
                     and not f.endswith("_result.jpg") 
                     and not f.endswith("_result.png")]

        if not all_files:
            print(f"\n[CẢNH BÁO] Không tìm thấy file ảnh hợp lệ nào (.jpg, .png) trong thư mục: {folder_path}\n")
            return

        all_files.sort()
        print(f"📁 Đang quét thư mục: {folder_path}")
        print(f"📸 Tìm thấy {len(all_files)} file ảnh cần phân tích.")

        # Thư mục lưu kết quả kiểm định
        output_dir = os.path.join(folder_path, "ket_qua_kiem_dinh")
        os.makedirs(output_dir, exist_ok=True)

        # 1. Kiểm tra xem có cấu thành phiên đa góc (truoc, phai, sau, trai) không
        view_map = {}
        unmapped_files = []
        for f in all_files:
            v = match_view_name(f)
            if v and v not in view_map:
                view_map[v] = os.path.join(folder_path, f)
            else:
                unmapped_files.append(f)

        # 2. Xác định mã sản phẩm chuẩn
        if not product_id:
            product_id = infer_product_id(folder_path, all_files)

        if not product_id:
            # Dò tự động từ ảnh đầu tiên
            sample_img = cv2.imread(os.path.join(folder_path, all_files[0]))
            if sample_img is not None:
                auto_id, sim = self.identify_product_from_image(sample_img)
                product_id = auto_id
                print(f"[*] AI tự động nhận diện mã bình: [{product_id}] (Độ tương đồng men: {sim*100:.1f}%)")
            else:
                product_id = "B1"
                print(f"[*] Không xác định được mã bình, sử dụng mặc định: [{product_id}]")
        else:
            print(f"[*] Áp dụng hồ sơ kiểm định theo mã bình: [{product_id}]")

        is_multiview_session = len(view_map) >= 2

        if is_multiview_session:
            self._process_multiview_session(folder_path, view_map, product_id, output_dir, unmapped_files)
        else:
            self._process_batch_images(folder_path, all_files, product_id, output_dir)

        print(f"\n📂 ĐÃ LƯU TOÀN BỘ KẾT QUẢ VÀO THƯ MỤC: {output_dir}")
        try:
            if os.name == "nt":
                os.startfile(output_dir)
        except Exception:
            pass

    def _process_multiview_session(
        self, folder_path: str, view_map: Dict[str, str], 
        product_id: str, output_dir: str, unmapped_files: List[str]
    ):
        """Xử lý phiên chụp đa góc 3D kèm Khử trùng lặp."""
        print("\n" + "=" * 72)
        print(f"  PHÁT HIỆN PHIÊN KIỂM ĐỊNH ĐA GÓC 3D ({len(view_map)} GÓC): {list(view_map.keys())}")
        print("  -> KÍCH HOẠT THUẬT TOÁN KHỬ TRÙNG LẶP ĐA GÓC 3D (MỤC 3.8 LUẬN VĂN)")
        print("=" * 72)

        start_t = time.time()
        session_summary = self.pipeline.inspect_session(
            product_id=product_id,
            view_images=view_map,
            output_dir=output_dir
        )
        total_time = time.time() - start_t

        # Chuẩn hóa tên ảnh kết quả gọn gàng: <product_id>_<view>_result.jpg và dọn file thừa
        for v, r in session_summary.get("view_reports", {}).items():
            res_img = r.get("result_image")
            if res_img and os.path.exists(res_img):
                target_img = os.path.join(output_dir, f"{product_id}_{v}_result.jpg")
                if os.path.abspath(res_img) != os.path.abspath(target_img):
                    shutil.move(res_img, target_img)
                r["result_image"] = target_img
            # Xóa file report json con nếu có để tránh rối mắt
            sub_json = os.path.splitext(res_img)[0] + ".json" if res_img else None
            if sub_json and os.path.exists(sub_json):
                try:
                    os.remove(sub_json)
                except Exception:
                    pass

        # In báo cáo bảng console
        print("\n" + "-" * 72)
        print(f"{'GÓC CHỤP':<12} | {'TÌNH TRẠNG':<16} | {'SỐ LỖI THÔ':<12} | {'HƯ HẠI (%)':<10}")
        print("-" * 72)
        for v, r in session_summary.get("view_reports", {}).items():
            status = "CÓ LỖI" if r.get("is_damaged") else "NGUYÊN VẸN"
            cnt = r.get("defect_count", 0)
            dmg = r.get("damage_percentage", 0.0)
            print(f"{v:<12} | {status:<16} | {cnt:<12} | {dmg:.2f}%")
        print("-" * 72)

        print(f"\n>> TỔNG SỐ LỖI THÔ BAN ĐẦU (CHƯA KHỬ) : {session_summary['raw_defect_count']} khuyết tật")
        print(f">> SỐ CẶP TRÙNG LẶP ĐƯỢC PHÁT HIỆN    : {session_summary['duplicate_pairs_found']} cặp")
        for p in session_summary.get("dedup_pairs", []):
            print(f"   * Gộp vết [{p['category'].upper()}] giữa góc '{p['primary'][0]}' và '{p['duplicate'][0]}' "
                  f"(dy={p['dy_norm']} <= 0.05, dh={p['dh_norm']} <= 0.08)")
        print(f">> SỐ KHUYẾT TẬT THỰC TẾ (SAU KHỬ TRÙNG) : {session_summary['deduplicated_defect_count']} LỖI DUY NHẤT")
        print(f">> PHÂN LOẠI CHI TIẾT (CD-MLP)         : {session_summary.get('classification_summary', 'N/A')}")
        print(f">> ĐÁNH GIÁ MỨC ĐỘ TỔNG QUAN           : {session_summary['severity']}")
        print(f">> THỜI GIAN XỬ LÝ TOÀN PHIÊN          : {total_time:.2f} giây")

        # Lưu file báo cáo văn bản
        txt_path = os.path.join(output_dir, "bao_cao_kiem_dinh.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("======================================================================\n")
            f.write("          BIÊN BẢN KIỂM ĐỊNH KHUYẾT TẬT GỐM SỨ ĐA GÓC 3D              \n")
            f.write("======================================================================\n")
            f.write(f"Mã sản phẩm        : {product_id}\n")
            f.write(f"Thư mục nguồn      : {folder_path}\n")
            f.write(f"Thời gian phân tích: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Tổng thời gian AI  : {total_time:.2f}s\n")
            f.write(f"Số góc chụp        : {list(view_map.keys())}\n")
            f.write(f"Số lỗi thô ban đầu : {session_summary['raw_defect_count']}\n")
            f.write(f"Số cặp trùng khớp  : {session_summary['duplicate_pairs_found']}\n")
            f.write(f"Số lỗi thực tế     : {session_summary['deduplicated_defect_count']}\n")
            f.write(f"Phân loại chi tiết : {session_summary.get('classification_summary', 'N/A')}\n")
            f.write(f"Đánh giá mức độ    : {session_summary['severity']}\n\n")
            f.write("DANH SÁCH KHUYẾT TẬT DUY NHẤT ĐÃ ĐƯỢC CHỨNG THỰC:\n")
            for idx, d in enumerate(session_summary.get("unique_defects", []), 1):
                f.write(f"  {idx}. Góc {d['view']} - {d['label']} tại bbox {d['raw']['bbox']}\n")
            f.write("======================================================================\n")

        # Lưu file JSON
        json_path = os.path.join(output_dir, "bao_cao_kiem_dinh.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(session_summary, f, ensure_ascii=False, indent=2)

        # Xử lý các file lẻ không thuộc 4 góc nếu có
        if unmapped_files:
            print(f"\n[*] Có {len(unmapped_files)} file ảnh phụ không thuộc 4 góc chuẩn, tiếp tục kiểm định lẻ...")
            self._process_batch_images(folder_path, unmapped_files, product_id, output_dir, append_mode=True)

    def _process_batch_images(
        self, folder_path: str, file_list: List[str], 
        product_id: str, output_dir: str, append_mode: bool = False
    ):
        """Xử lý danh sách ảnh đơn lẻ theo lô (Batch Images)."""
        if not append_mode:
            print("\n" + "=" * 72)
            print(f"  CHẾ ĐỘ KIỂM ĐỊNH HÀNG LOẠT (BATCH MODE): {len(file_list)} ẢNH")
            print("=" * 72)

        results = []
        print("\n" + "-" * 72)
        print(f"{'TÊN FILE':<24} | {'GÓC/HỒ SƠ':<16} | {'TÌNH TRẠNG':<16} | {'SỐ LỖI':<8}")
        print("-" * 72)

        for fn in file_list:
            img_p = os.path.join(folder_path, fn)
            v_guess = match_view_name(fn) or "truoc"
            prof_id = resolve_profile_id(product_id, v_guess, self.pipeline.profiles_dir)
            if not prof_id:
                prof_id = f"{product_id}_01_front" if os.path.exists(os.path.join(self.pipeline.profiles_dir, f"{product_id}_01_front_profile.pt")) else "B1_01_front"

            try:
                rep = self.pipeline.inspect_return(
                    return_img_path=img_p,
                    product_id=prof_id,
                    output_dir=output_dir
                )
                res_img = rep.get("result_image")
                if res_img and os.path.exists(res_img):
                    tgt_name = f"result_{os.path.splitext(fn)[0]}.jpg"
                    tgt_p = os.path.join(output_dir, tgt_name)
                    if os.path.abspath(res_img) != os.path.abspath(tgt_p):
                        shutil.copy2(res_img, tgt_p)
                    rep["saved_result_image"] = tgt_p

                status = "CÓ LỖI" if rep.get("is_damaged") else "NGUYÊN VẸN"
                cnt = rep.get("defect_count", 0)
                print(f"{fn:<24} | {prof_id:<16} | {status:<16} | {cnt:<8}")
                results.append({"file": fn, "profile": prof_id, "report": rep})
            except Exception as e:
                print(f"{fn:<24} | {prof_id:<16} | [LỖI]: {str(e)[:25]} | -")

        print("-" * 72)

        if not append_mode:
            # Lưu tóm tắt batch
            txt_path = os.path.join(output_dir, "bao_cao_kiem_dinh.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("======================================================================\n")
                f.write("             BIÊN BẢN KIỂM ĐỊNH HÀNG LOẠT ẢNH GỐM SỨ                  \n")
                f.write("======================================================================\n")
                f.write(f"Mã sản phẩm        : {product_id}\n")
                f.write(f"Thư mục nguồn      : {folder_path}\n")
                f.write(f"Thời gian phân tích: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Tổng số ảnh        : {len(file_list)}\n\n")
                for r in results:
                    fn = r["file"]
                    rep = r["report"]
                    dmg = rep.get("damage_percentage", 0.0)
                    cnt = rep.get("defect_count", 0)
                    f.write(f"* {fn} -> {cnt} lỗi ({dmg:.2f}% diện tích) - {rep.get('severity')}\n")
                    for d in rep.get("defects", []):
                        f.write(f"    + {d.get('label')} tại bbox {d.get('bbox')}\n")
                f.write("======================================================================\n")


def main():
    folder_arg = None
    pid_arg = None

    if len(sys.argv) > 1:
        folder_arg = sys.argv[1]
    if len(sys.argv) > 2:
        pid_arg = sys.argv[2]

    inspector = FolderInspector()

    if folder_arg:
        inspector.inspect_folder(folder_arg, pid_arg)
        return

    while True:
        try:
            print("-" * 72)
            u_in = input("👉 Kéo thả THƯ MỤC ẢNH vào đây rồi ấn Enter (hoặc gõ 'q' để thoát): ").strip()
            if not u_in:
                continue
            if u_in.lower() in ["q", "quit", "exit"]:
                print(">> Đã thoát chương trình.")
                break

            inspector.inspect_folder(u_in)
            print("\n")
        except KeyboardInterrupt:
            print("\n>> Đã dừng chương trình.")
            break
        except Exception as e:
            print(f"\n[LỖI]: {e}\n")


if __name__ == "__main__":
    main()

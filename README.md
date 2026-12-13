# CS115-SAM-DEMO

# Tổng Hợp Thực Nghiệm & Hình Ảnh Chuẩn Bị Slide (Paper SAM — ICLR 2021)

Tài liệu này phân loại toàn bộ hình ảnh trong thư mục `SLIDE_READY/` theo đúng **3 tác vụ thực nghiệm của paper** (*Image Classification from Scratch*, *Finetuning Pretrained Models*, *Learning with Noisy Labels*) và **Phần Lý thuyết / Thuật toán**, kèm đầy đủ **Model, Dataset, Phương pháp train, Schedule, Hyperparameters** và **Kết quả thực tế** đã chạy.

---

## Tác vụ 1: Phân loại ảnh từ đầu (*Image Classification from Scratch*)

### Thí nghiệm 1A — Mô hình chuẩn hiệu năng cao (`WideResNet-28-10` trên CIFAR-10 Clean)

- **Model:** `WideResNet-28-10` (~36.5M params) — Sơ đồ: [`arch_01_wrn28_10.svg`](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/arch_01_wrn28_10.svg)
- **Dataset:** CIFAR-10 Clean (50,000 train / 10,000 test, 10 lớp, 32×32)
  - *Data Augmentation:* `RandomCrop(32, padding=4)` + `RandomHorizontalFlip()` + Normalize
- **Phương pháp train:** So sánh **SGD (Baseline)** vs **SAM (Base optimizer = SGD)**
- **Schedule:** `CosineAnnealingLR` (không warmup)
  - SGD: **200 epochs**
  - SAM: **110 epochs**
- **Hyperparameters:**
  - `Batch Size = 256`
  - `Initial LR = 0.1`
  - `Momentum = 0.9`
  - `Weight Decay = 5e-4`
  - `SAM Neighborhood Size ρ = 0.05`
  - `Seed = 42`
- **Kết quả thực tế:**
  - **SGD (200 epochs):** Best Test Acc = **96.06%** (Min Error = **3.94%**) | Final = **96.01%**
  - **SAM (110 epochs, ρ = 0.05):** Best Test Acc = **96.45%** (Min Error = **3.55%**) | Final = **96.23%**
  - **Nhận xét:** Dù chạy ít epoch hơn gần một nửa (110 vs 200), SAM vẫn vượt SGD **+0.39%** Test Accuracy.

![WideResNet-28-10 SGD vs SAM trên CIFAR-10](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/03_wrn28_10_sgd_vs_sam_cifar10.png)
![CIFAR-10 Dataset Samples (10 Classes)](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/15_cifar10_dataset_samples.png)

---

### Thí nghiệm 1B — Đo Độ Phẳng Bề Mặt Loss & Phổ Hessian (`CompactConvNetNoBN` trên CIFAR-10 Clean)

- **Model:** `CompactConvNetNoBN` (~0.36M params, **bỏ BatchNorm** để Hessian phản ánh chính xác độ cong hình học) — Sơ đồ: [`arch_03_compact_cnn_no_bn.svg`](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/arch_03_compact_cnn_no_bn.svg)
- **Dataset:** CIFAR-10 Clean (50,000 train / 10,000 test)
- **Phương pháp train:** So sánh **SGD (Baseline)** vs **SAM (Base optimizer = SGD)**
- **Schedule:** `CosineAnnealingLR` — **100 epochs**
- **Hyperparameters:**
  - `Batch Size = 256`
  - `Initial LR = 0.1`
  - `Momentum = 0.9`
  - `Weight Decay = 5e-4`
  - `SAM Neighborhood Size ρ = 0.05`
- **Kết quả thực tế (Unified Run trên Kaggle — `CompactConvNetNoBN`, 100 epochs, `CosineAnnealingLR`):**
  - **CIFAR-10 Clean (`ρ = 0.05`):**
    - **SGD:** Test Acc = **89.12%** | Test Loss = **0.3622** | $\lambda_{\max}$ = **52.29** ($\lambda_1/\lambda_5 = 2.98$)
    - **SAM:** Test Acc = **89.43%** | Test Loss = **0.3195** | $\lambda_{\max}$ = **13.91** ($\lambda_1/\lambda_5 = 1.55$) → $\lambda_{\max}$ giảm **3.76 lần**!
  - **CIFAR-10 + 20% Label Noise (`ρ = 0.10`):**
    - **SGD:** Clean Test Acc = **83.47%** | Test Loss = **0.6326**
    - **SAM:** Clean Test Acc = **85.44%** | Test Loss = **0.6196** (+1.97% Test Acc, ít nhớ vẹt nhãn nhiễu hơn hẳn).
  - **Độ bền nhiễu (Input Gaussian Noise $\sigma = 0 \to 0.25$ & Weight Perturbation):** SAM giữ độ chính xác vượt trội hơn SGD khi tăng nhiễu.

![CompactConvNetNoBN Acc, Loss & Hessian](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/compact_01_clean_acc_loss_and_hessian.png)
![CompactConvNetNoBN 3D Loss Landscape](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/compact_02_clean_3d_loss_landscape.png)
![CompactConvNetNoBN 20% Label Noise Acc & Loss](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/compact_03_noise20_acc_and_loss.png)
![CompactConvNetNoBN Input & Weight Perturbation](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/compact_04_perturbation_robustness.png)

---

## Tác vụ 2: Finetune mô hình được pretrain (*Finetuning Pretrained Models*)

### Thí nghiệm 2A & 2B — Finetune `ResNet-50` (Pretrained ImageNet-1K) trên CIFAR-100 Clean & 20% Label Noise

- **Model:** `ResNet-50` (pretrained ImageNet-1K `IMAGENET1K_V2`, thay lớp `fc` sang 100 classes)
- **Dataset:** **CIFAR-100** (resize `128×128`, 50,000 train / 10,000 test, 100 classes)
  - Chạy 2 thiết lập: **CIFAR-100 Clean** và **CIFAR-100 + 20% Symmetric Label Noise**
  - *Data Augmentation:* `Resize(128)` + `RandomCrop(128, padding=12)` + `RandomHorizontalFlip()` + ImageNet Normalize
- **Phương pháp train:** So sánh **SGD (Baseline)** vs **SAM (Base optimizer = SGD)**
- **Schedule:** `CosineAnnealingLR` — **25 epochs**
- **Hyperparameters:**
  - `Batch Size = 128`
  - `Initial LR = 0.01`
  - `Momentum = 0.9`
  - `Weight Decay = 5e-4`
  - `SAM Neighborhood Size ρ = 0.05` *(đúng chuẩn Appendix C.3 của paper)*
  - `Seed = 42`
- **Kết quả thực tế (đã chạy xong trên Kaggle):**
  - **CIFAR-100 Clean (`ρ = 0.05`):**
    - **SGD:** Best Test Acc = **87.29%** | Final = **87.26%**
    - **SAM:** Best Test Acc = **88.20%** | Final = **88.19%** (**+0.91%** Best Test Acc, Test Loss giảm rõ từ ~0.57 xuống ~0.43)
  - **CIFAR-100 + 20% Label Noise (`ρ = 0.05`):**
    - **SGD:** Best Test Acc = **81.95%** | Final = **77.78%** *(nhớ vẹt nhãn nhiễu nên Test Acc sụt mạnh)*
    - **SAM:** Best Test Acc = **84.27%** | Final = **80.98%** (**+2.32%** Best, **+3.20%** Final Test Acc)

![Finetuning Pretrained ResNet-50 on CIFAR-100 Clean](./02_Tac_Vu_2_Finetune_Pretrained/finetune_c100_clean.png)
![Finetuning Pretrained ResNet-50 on CIFAR-100 + 20% Label Noise](./02_Tac_Vu_2_Finetune_Pretrained/finetune_c100_noise20.png)

### Thí nghiệm 2C — Tái hiện Bảng 3: Finetune `EfficientNet-b7` trên `Flowers-102` (`ρ = 0.05`)

- **Cấu hình (`1500 steps`, `img_size = 380`, `batch_size = 128`, `micro_batch = 16`, `lr = 0.004`, `wd = 1e-5`, `ρ = 0.05`):**
  - **No-SAM (SGD):** Test Acc = **91.19%** | Test Error = **8.81%**
  - **SAM (`ρ = 0.05`):** Test Acc = **92.94%** | Test Error = **7.06%** (**-1.75% Error**)

![Table 3 EfficientNet-b7 Flowers-102](./02_Tac_Vu_2_Finetune_Pretrained/18_table3_effnet_b7_flowers102.png)

---

## Tác vụ 3: Học có nhiễu (*Learning with Noisy Labels* & Độ bền trước nhiễu)

### Thí nghiệm 3A — Huấn luyện với Nhiễu Nhãn Đối Xứng 20% / 40% / 60% (`ResNet-32` trên CIFAR-10)

- **Minh họa trực quan 2 loại nhiễu (Label Noise 0%→60% & Input Pixel Noise σ = 0→0.25):**

![Minh họa trực quan Label Noise và Pixel Noise](./03_Tac_Vu_3_Hoc_Co_Nhieu/14_visual_noise_samples.png)

- **Model:** `ResNet-32` (~0.46M params) — Sơ đồ: [`arch_02_resnet32.svg`](./03_Tac_Vu_3_Hoc_Co_Nhieu/arch_02_resnet32.svg)
- **Dataset:** CIFAR-10 với **Symmetric Label Noise** ở 3 mức trên tập train: **20%**, **40%**, **60%** (tập test giữ sạch để đo khả năng tổng quát hóa thật sự).
  - *Data Augmentation:* `RandomCrop(32, padding=4)` + `RandomHorizontalFlip()` + Normalize
- **Phương pháp train:** So sánh **SGD (Baseline)** vs **SAM (Base optimizer = SGD)**
- **Schedule:** **5-Epoch Linear Warmup** (`LR: 0.001 → 0.1`) + **195-Epoch CosineAnnealingLR** (Tổng = **200 epochs**)
- **Hyperparameters:**
  - `Batch Size = 256`
  - `Peak LR = 0.1` (sau 5 epoch warmup từ `0.001`)
  - `Momentum = 0.9`
  - `Weight Decay = 5e-4`
  - `SAM Neighborhood Size ρ = 0.10` *(theo Section 3.3 & Table 8 của paper: tăng ρ lên 0.10 khi có nhiễu nhãn)*
  - `Seed = 42`
- **Kết quả thực tế (Clean Test Accuracy):**
  - **20% Label Noise:** SGD Final = **83.13%** (Best = 85.98%) | SAM Final = **89.29%** (Best = 89.79%) → **SAM vượt +6.16%**
  - **40% Label Noise:** SGD Final = **69.90%** (Best = 81.95%) | SAM Final = **83.63%** (Best = 86.32%) → **SAM vượt +13.73%**
  - **60% Label Noise:** SGD Final = **50.58%** (Best = 74.13%) | SAM Final = **75.11%** (Best = 81.59%) → **SAM vượt +24.53%**
  - **Nhận xét:** SGD học vẹt nhãn nhiễu nên Test Accuracy sụt mạnh ở nửa sau quá trình train; SAM nhờ tối ưu vùng phẳng nên kháng nhiễu cực tốt.

![Đường cong Test Accuracy với 20%, 40%, 60% Label Noise](./03_Tac_Vu_3_Hoc_Co_Nhieu/06_robustness_label_noise_20_40_60.png)
![Biểu đồ cột tổng hợp và LR Schedule Warmup + Cosine](./03_Tac_Vu_3_Hoc_Co_Nhieu/07_robustness_bar_and_lr_schedule.png)

### Thí nghiệm 3C — Tái hiện Đầy đủ Bảng 4 trên Server 156 (`ResNet-32`, `20% / 40% / 60% / 80%` Noise)

- **Cấu hình (`m-sharpness` micro-batch = 128, `batch_size = 256`, `lr = 0.1`, `wd = 5e-4`, `200 epochs`, `ρ = 0.1` cho 20–60% và `ρ = 0.05` cho 80%):**
  - **20% Label Noise:** `SGD` = **83.07%** | `SAM` = **90.74%** | **`Bootstrap + SAM`** = **92.11%** (**+9.04%**)
  - **40% Label Noise:** `SGD` = **67.57%** | `SAM` = **86.86%** | **`Bootstrap + SAM`** = **88.79%** (**+21.22%**)
  - **60% Label Noise:** `SGD` = **47.73%** | `SAM` = **83.67%** | **`Bootstrap + SAM`** = **84.87%** (**+37.14%**)
  - **80% Label Noise:** `SGD` = **25.65%** | `SAM` = **31.66%** | **`Bootstrap + SAM`** = **32.04%** (**+6.39%**)

![Table 4 Server 156 Learning Curves](./03_Tac_Vu_3_Hoc_Co_Nhieu/16_table4_server156_curves.png)
![Table 4 Server 156 Summary Bar Chart](./03_Tac_Vu_3_Hoc_Co_Nhieu/17_table4_server156_summary_bar.png)

---

### Thí nghiệm 3B — Kiểm tra độ bền trước Nhiễu Trọng Số & Nhiễu Điểm Ảnh Đầu Vào (`ResNet-32`)

- **Model:** Các checkpoint đã train ở Thí nghiệm 3A (`ResNet-32`, SGD vs SAM).
- **Cách đo:**
  1. **Weight Perturbation:** Cộng nhiễu Gaussian trực tiếp vào trọng số mô hình lúc test để kiểm tra độ nhạy của điểm cực tiểu.
  2. **Gaussian Input Pixel Noise:** Cộng nhiễu Gaussian vào ảnh test với độ lệch chuẩn tăng dần $\sigma \in [0.00, 0.25]$ (như hàng dưới cùng trong ảnh minh họa `14_visual_noise_samples.png`).

![Độ bền trước nhiễu trọng số và nhiễu đầu vào](./03_Tac_Vu_3_Hoc_Co_Nhieu/08_robustness_weight_and_input_perturbation.png)

---

## Phần 0: Hình minh họa Thuật toán & Lý thuyết Độ Phẳng (Dùng cho phần Method)

Các file dưới đây là **hình giải thích cơ chế toán học / thuật toán** (không phải kết quả chạy benchmark):

1. [`01_demo_2d_3d_animation.gif`](./00_Ly_Thuyet_Va_Thuat_Toan/01_demo_2d_3d_animation.gif) — Animation 2D/3D trực quan quỹ đạo đi tìm điểm phẳng của SAM vs SGD.
2. [`02_sam_schematic_and_2d_contour.png`](./00_Ly_Thuyet_Va_Thuat_Toan/02_sam_schematic_and_2d_contour.png) — Sơ đồ minh họa SAM + đường đồng mức 2D.
3. [`09_sam_pseudocode_4steps_1row.png`](./00_Ly_Thuyet_Va_Thuat_Toan/09_sam_pseudocode_4steps_1row.png) — Tóm tắt 4 bước Algorithm 1 trên 1 hàng.
4. Thư mục [`algo_steps/`](./00_Ly_Thuyet_Va_Thuat_Toan/algo_steps) (`algo_step0_init.png` → `algo_step4_update.png`) — 5 hình tách rời từng bước theo mã giả Algorithm 1 (chiếu 5 slide liên tiếp).
5. [`10_1d_oxy_sharp_vs_sam.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10_1d_oxy_sharp_vs_sam.png), [`10b_1d_oxy_sharp_vs_flat_no_sam.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10b_1d_oxy_sharp_vs_flat_no_sam.png), [`10c_1d_oxy_generalization_gap_only.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10c_1d_oxy_generalization_gap_only.png), [`10d_1d_oxy_pacbayes_decomposition.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10d_1d_oxy_pacbayes_decomposition.png) — Các đồ thị 1D Oxy (Generalization Gap, Sharp vs Flat, phân tách PAC-Bayes).
6. [`11_3d_xyz_sharp_vs_flat.png`](./00_Ly_Thuyet_Va_Thuat_Toan/11_3d_xyz_sharp_vs_flat.png) & [`11_3d_xyz_sharp_vs_flat_turntable.gif`](./00_Ly_Thuyet_Va_Thuat_Toan/11_3d_xyz_sharp_vs_flat_turntable.gif) — Bề mặt 3D Oxyz (nhọn vs phẳng).
7. [`12_sharpness_definition_visual.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12_sharpness_definition_visual.png), [`12b_max_neighborhood_loss.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12b_max_neighborhood_loss.png), [`12c_taylor_tangent_plane_3d.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12c_taylor_tangent_plane_3d.png), [`12d_hessian_complexity_on2.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12d_hessian_complexity_on2.png), [`12e_hessian_vector_product_hvp.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12e_hessian_vector_product_hvp.png) — Định nghĩa Sharpness, mặt dốc Taylor 3D, độ phức tạp Hessian $\mathcal{O}(n^2)$ & AutoDiff HVP $\mathcal{O}(n)$.
8. [`13_4curves_train_test_sgd_vs_sam.png`](./00_Ly_Thuyet_Va_Thuat_Toan/13_4curves_train_test_sgd_vs_sam.png) — 4 đường Train/Test giải thích khoảng cách tổng quát hóa (Generalization Gap).


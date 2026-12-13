# CS115-SAM-DEMO

Tổng hợp toàn bộ code, log, số liệu thực nghiệm và hình ảnh minh họa cho bài báo **"Sharpness-Aware Minimization for Efficiently Improving Generalization"** (Foret et al., ICLR 2021), được sắp xếp theo **đúng thứ tự các mục trong bài báo gốc**:

- **Section 2 — Thuật toán & Lý thuyết:** [`00_Ly_Thuyet_Va_Thuat_Toan/`](./00_Ly_Thuyet_Va_Thuat_Toan)
- **Section 3.1 (Table 1 & 2) — Phân loại ảnh từ đầu:** [`01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/`](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau)
- **Section 3.2 (Table 3) — Finetuning Pretrained Models:** [`02_Tac_Vu_2_Finetune_Pretrained/`](./02_Tac_Vu_2_Finetune_Pretrained)
- **Section 3.3 (Table 4) — Kháng nhiễu nhãn (Label Noise):** [`03_Tac_Vu_3_Hoc_Co_Nhieu/`](./03_Tac_Vu_3_Hoc_Co_Nhieu)
- **Section 4.2 (Fig. 1 & 3) — Phân tích Phổ Hessian & 3D Loss Landscape:** [`04_Phan_Tich_Hessian_Va_3D_Landscape/`](./04_Phan_Tich_Hessian_Va_3D_Landscape)

---

## Section 2: Lý thuyết & Thuật toán SAM (`00_Ly_Thuyet_Va_Thuat_Toan/`)

1. [`01_demo_2d_3d_animation.gif`](./00_Ly_Thuyet_Va_Thuat_Toan/01_demo_2d_3d_animation.gif) — Animation 2D/3D trực quan quỹ đạo tối ưu của SGD vs SAM.
2. [`02_sam_schematic_and_2d_contour.png`](./00_Ly_Thuyet_Va_Thuat_Toan/02_sam_schematic_and_2d_contour.png) — Sơ đồ minh họa vector cập nhật SAM (chuẩn góc $180^\circ$ giữa $\hat{\epsilon}(w_t)$ và $-\eta\nabla L(w_t)$) + đường đồng mức 2D.
3. [`09_sam_pseudocode_4steps_1row.png`](./00_Ly_Thuyet_Va_Thuat_Toan/09_sam_pseudocode_4steps_1row.png) & [`algo_steps/`](./00_Ly_Thuyet_Va_Thuat_Toan/algo_steps) — 4 bước Algorithm 1 (1 hàng + 5 slide tách bước).
4. [`10c_1d_oxy_generalization_gap_only.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10c_1d_oxy_generalization_gap_only.png), [`10b_1d_oxy_sharp_vs_flat_no_sam.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10b_1d_oxy_sharp_vs_flat_no_sam.png), [`10_1d_oxy_sharp_vs_sam.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10_1d_oxy_sharp_vs_sam.png), [`10d_1d_oxy_pacbayes_decomposition.png`](./00_Ly_Thuyet_Va_Thuat_Toan/10d_1d_oxy_pacbayes_decomposition.png) — Đồ thị 1D Oxy: Generalization Gap, Sharp vs Flat, và phân tách $L_{\mathcal{S}}^{\mathrm{SAM}} = \mathrm{Sharpness} + L_{\mathcal{S}}$.
5. [`11_3d_xyz_sharp_vs_flat.png`](./00_Ly_Thuyet_Va_Thuat_Toan/11_3d_xyz_sharp_vs_flat.png) & [`11_3d_xyz_sharp_vs_flat_turntable.gif`](./00_Ly_Thuyet_Va_Thuat_Toan/11_3d_xyz_sharp_vs_flat_turntable.gif) — Bề mặt 3D Oxyz (nhọn vs phẳng).
6. [`12_sharpness_definition_visual.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12_sharpness_definition_visual.png), [`12b_max_neighborhood_loss.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12b_max_neighborhood_loss.png), [`12c_taylor_tangent_plane_3d.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12c_taylor_tangent_plane_3d.png), [`12d_hessian_complexity_on2.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12d_hessian_complexity_on2.png), [`12e_hessian_vector_product_hvp.png`](./00_Ly_Thuyet_Va_Thuat_Toan/12e_hessian_vector_product_hvp.png) — Định nghĩa Sharpness, mặt dốc Taylor 3D, độ phức tạp Hessian $\mathcal{O}(n^2)$ & AutoDiff HVP $\mathcal{O}(n)$.
7. [`13_4curves_train_test_sgd_vs_sam.png`](./00_Ly_Thuyet_Va_Thuat_Toan/13_4curves_train_test_sgd_vs_sam.png) — 4 đường Train/Test (SGD vs SAM).

---

## Section 3.1 (Table 1 & 2): Phân loại ảnh từ đầu (*Image Classification from Scratch*)

### Thực nghiệm Table 1 — `WideResNet-28-10` trên CIFAR-10 Clean (Kaggle)

- **Model:** `WideResNet-28-10` (~36.5M params) — Sơ đồ: [`arch_01_wrn28_10.svg`](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/arch_01_wrn28_10.svg)
- **Dataset:** CIFAR-10 Clean (50,000 train / 10,000 test, 10 lớp, 32×32) — *Aug:* `RandomCrop(32, padding=4)` + `RandomHorizontalFlip()`
- **Optimizer & Schedule:** **SGD** (200 epochs) vs **SAM** (110 epochs, `ρ = 0.05`), `CosineAnnealingLR`
- **Hyperparameters:** `Batch = 256`, `LR = 0.1`, `Momentum = 0.9`, `WD = 5e-4`, `Seed = 42`
- **Kết quả:**
  - **SGD (200 epochs):** Best Test Acc = **96.06%** (Min Error = **3.94%**) | Final = **96.01%**
  - **SAM (110 epochs, ρ = 0.05):** Best Test Acc = **96.45%** (Min Error = **3.55%**) | Final = **96.23%**

![CIFAR-10 Dataset Samples (10 Classes)](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/15_cifar10_dataset_samples.png)
![WideResNet-28-10 SGD vs SAM trên CIFAR-10](./01_Tac_Vu_1_Phan_Loai_Anh_Tu_Dau/03_wrn28_10_sgd_vs_sam_cifar10.png)

*(Ghi chú Table 2 — ImageNet-1K `ResNet-50/101/152`: Tham chiếu trực tiếp số liệu từ Table 2 của bài báo gốc).*

---

## Section 3.2 (Table 3): Finetuning Pretrained Models (`02_Tac_Vu_2_Finetune_Pretrained/`)

### Thực nghiệm 2A — Chuẩn Table 3: `EfficientNet-b7` trên `Flowers-102` (Kaggle T4, `ρ = 0.05`)

- **Model:** `EfficientNet-b7` (ImageNet pretrained, freeze BatchNorm stats)
- **Dataset:** `Flowers-102` (`img_size = 380`)
- **Hyperparameters & Schedule:** `CosineAnnealingLR` (`1500 steps`), `img_size = 380`, `Batch = 128` (`micro_batch = 16`), `LR = 0.004`, `Momentum = 0.9`, `WD = 1e-5`, `ρ = 0.05` (freeze BatchNorm stats theo Appendix C.2).
- **Kết quả:**
  - **No-SAM (SGD):** Test Acc = **91.19%** | Test Error = **8.81%**
  - **SAM (`ρ = 0.05`):** Test Acc = **92.94%** | Test Error = **7.06%** (**-1.75% Error**)

![Table 3 EfficientNet-b7 Flowers-102](./02_Tac_Vu_2_Finetune_Pretrained/18_table3_effnet_b7_flowers102.png)

### Thực nghiệm 2B — Mở rộng: `ResNet-50` trên CIFAR-100 Clean & 20% Label Noise (`ρ = 0.05`)

- **Model & Dataset:** `ResNet-50` (ImageNet-1K `IMAGENET1K_V2`) trên **CIFAR-100** (`128×128`), `25 epochs`, `CosineAnnealingLR`, `Batch = 128`, `LR = 0.01`, `WD = 5e-4`, `ρ = 0.05`
- **Kết quả:**
  - **CIFAR-100 Clean:** SGD Best = **87.29%** | SAM Best = **88.20%** (**+0.91%**)
  - **CIFAR-100 + 20% Label Noise:** SGD Final = **77.78%** (Best 81.95%) | SAM Final = **80.98%** (Best 84.27%, **+3.20%** Final)

![Finetuning Pretrained ResNet-50 on CIFAR-100 Clean](./02_Tac_Vu_2_Finetune_Pretrained/finetune_c100_clean.png)
![Finetuning Pretrained ResNet-50 on CIFAR-100 + 20% Label Noise](./02_Tac_Vu_2_Finetune_Pretrained/finetune_c100_noise20.png)

---

## Section 3.3 (Table 4): Kháng nhiễu nhãn (`03_Tac_Vu_3_Hoc_Co_Nhieu/`)

### Thực nghiệm 3A — Đầy đủ Table 4 trên Server 156 (`ResNet-32`, `20% / 40% / 60% / 80%` Noise)

- **Model:** `ResNet-32` (`464,154` params) — Sơ đồ: [`arch_02_resnet32.svg`](./03_Tac_Vu_3_Hoc_Co_Nhieu/arch_02_resnet32.svg)
- **Dataset:** CIFAR-10 với Symmetric Label Noise `20%, 40%, 60%, 80%` (Test giữ sạch)
- **Cấu hình:** `200 epochs`, `Batch = 256`, `micro_batch m = 128`, `LR = 0.1`, `CosineAnnealingLR`, `WD = 5e-4`, `ρ = 0.1` (20–60%) & `ρ = 0.05` (80%)
- **Kết quả (Final Clean Test Accuracy):**
  - **20% Noise:** `SGD` = **83.07%** | `SAM` = **90.74%** | **`Bootstrap + SAM`** = **92.11%** (**+9.04%**)
  - **40% Noise:** `SGD` = **67.57%** | `SAM` = **86.86%** | **`Bootstrap + SAM`** = **88.79%** (**+21.22%**)
  - **60% Noise:** `SGD` = **47.73%** | `SAM` = **83.67%** | **`Bootstrap + SAM`** = **84.87%** (**+37.14%**)
  - **80% Noise:** `SGD` = **25.65%** | `SAM` = **31.66%** | **`Bootstrap + SAM`** = **32.04%** (**+6.39%**)

![Minh họa trực quan Label Noise và Pixel Noise](./03_Tac_Vu_3_Hoc_Co_Nhieu/14_visual_noise_samples.png)
![Table 4 Server 156 Learning Curves](./03_Tac_Vu_3_Hoc_Co_Nhieu/16_table4_server156_curves.png)
![Table 4 Server 156 Summary Bar Chart](./03_Tac_Vu_3_Hoc_Co_Nhieu/17_table4_server156_summary_bar.png)

### Thực nghiệm 3B — Kaggle Warmup Schedule (`20/40/60%`) & Độ bền nhiễu Trọng số / Điểm ảnh đầu vào (`ResNet-32`)

- **Schedule:** 5-Epoch Linear Warmup (`0.001 → 0.1`) + 195-Epoch CosineAnnealingLR (`ρ = 0.10`)
  - **20%:** SGD `83.13%` vs SAM `89.29%` | **40%:** SGD `69.90%` vs SAM `83.63%` | **60%:** SGD `50.58%` vs SAM `75.11%`

![Đường cong Test Accuracy với 20%, 40%, 60% Label Noise](./03_Tac_Vu_3_Hoc_Co_Nhieu/06_robustness_label_noise_20_40_60.png)
![Biểu đồ cột tổng hợp và LR Schedule Warmup + Cosine](./03_Tac_Vu_3_Hoc_Co_Nhieu/07_robustness_bar_and_lr_schedule.png)
![Độ bền trước nhiễu trọng số và nhiễu đầu vào](./03_Tac_Vu_3_Hoc_Co_Nhieu/08_robustness_weight_and_input_perturbation.png)

---

## Section 4.2 (Fig. 1 & 3): Phân tích Phổ Hessian & 3D Loss Landscape (`04_Phan_Tich_Hessian_Va_3D_Landscape/`)

- **Model:** `CompactConvNetNoBN` (~0.36M params, **bỏ BatchNorm** theo đúng Section 4.2 để tránh làm sai lệch phổ Hessian) — Sơ đồ: [`arch_03_compact_cnn_no_bn.svg`](./04_Phan_Tich_Hessian_Va_3D_Landscape/arch_03_compact_cnn_no_bn.svg)
- **Cấu hình:** CIFAR-10, `100 epochs`, `Batch = 256`, `LR = 0.1`, `CosineAnnealingLR`, `WD = 5e-4`
- **Kết quả (Kaggle Unified Run):**
  - **CIFAR-10 Clean (`ρ = 0.05`):**
    - **SGD:** Test Acc = **89.12%** | Test Loss = **0.3622** | $\lambda_{\max}$ = **52.29** ($\lambda_1/\lambda_5 = 2.98$)
    - **SAM:** Test Acc = **89.43%** | Test Loss = **0.3195** | $\lambda_{\max}$ = **13.91** ($\lambda_1/\lambda_5 = 1.55$) → **$\lambda_{\max}$ giảm 3.76 lần!**
  - **CIFAR-10 + 20% Label Noise (`ρ = 0.10`):** SGD `83.47%` vs SAM `85.44%` (**+1.97%**)
- **Kết quả đo Mật độ Phổ Hessian $p(\lambda)$ bằng SLQ (Server 156 — `CompactConvNetNoBN`, `318,026` params, `n_v = 10`, `lanczos_steps = 50`, `2,048` mẫu):**
  - **Epoch 1:** SGD $\lambda_{\max} = 0.12$ ($\lambda_{\max}/\lambda_5 = 1.04$) | SAM $\lambda_{\max} = 0.12$ ($1.04$)
  - **Epoch 50:** SGD $\lambda_{\max} = 13.68$ ($1.50$) | SAM $\lambda_{\max} = 10.11$ ($1.47$)
  - **Epoch 100:** SGD $\lambda_{\max} = \mathbf{53.19}$ ($\lambda_{\max}/\lambda_5 = \mathbf{2.15}$, Test Acc `89.26%`) vs SAM $\lambda_{\max} = \mathbf{18.79}$ ($\lambda_{\max}/\lambda_5 = \mathbf{1.69}$, Test Acc `89.44%`) → **$\lambda_{\max}$ của SAM giảm 2.83 lần** và phổ $p(\lambda)$ co gọn sát về 0 hơn hẳn!

![Figure 3 Left Hessian Eigenvalue Density via SLQ](./04_Phan_Tich_Hessian_Va_3D_Landscape/19_fig3_left_hessian_density.png)
![CompactConvNetNoBN Acc, Loss & Hessian](./04_Phan_Tich_Hessian_Va_3D_Landscape/compact_01_clean_acc_loss_and_hessian.png)
![CompactConvNetNoBN 3D Loss Landscape](./04_Phan_Tich_Hessian_Va_3D_Landscape/compact_02_clean_3d_loss_landscape.png)
![CompactConvNetNoBN 20% Label Noise Acc & Loss](./04_Phan_Tich_Hessian_Va_3D_Landscape/compact_03_noise20_acc_and_loss.png)
![CompactConvNetNoBN Input & Weight Perturbation](./04_Phan_Tich_Hessian_Va_3D_Landscape/compact_04_perturbation_robustness.png)

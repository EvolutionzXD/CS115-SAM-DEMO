# Báo cáo Tổng hợp Thực nghiệm SAM (ICLR 2021) — Server 156

## Bảng 4: Robustness to Label Noise (ResNet-32, CIFAR-10, 200 epochs — Clean Test Acc %)

| Method | 20% (Ours / Paper) | 40% (Ours / Paper) | 60% (Ours / Paper) | 80% (Ours / Paper) |
| :--- | :---: | :---: | :---: | :---: |
| `sgd` | 83.07% / 84.8% | 67.57% / 68.8% | 47.73% / 48.2% | 25.65% / 26.2% |
| `sam` | 90.74% / 95.1% | 86.86% / 93.4% | 83.67% / 90.5% | 31.66% / 77.9% |
| `bootstrap_sam` | 92.11% / 95.4% | 88.79% / 94.2% | 84.87% / 91.8% | 32.04% / 79.9% |

## Bảng 1: Image Classification From Scratch (WRN-28-10, 200 epochs — Test Error %)

| Dataset | Aug | SGD (Ours / Paper) | SAM (Ours / Paper) |
| :--- | :--- | :---: | :---: |
| `cifar10` | `basic` | — / 3.5% | — / 2.7% |
| `cifar10` | `cutout` | — / 2.6% | — / 2.3% |
| `cifar100` | `basic` | — / 18.8% | — / 16.5% |
| `cifar100` | `cutout` | — / 16.9% | — / 14.9% |

## Bảng 3: Finetuning Pretrained EfficientNet-b7 (Test Error %, ρ = 0.05)

| Dataset | No-SAM (Ours / Paper) | SAM (Ours / Paper ρ=0.05) |
| :--- | :---: | :---: |
| `flowers102` | 8.81% / 1.16% | 7.06% / 0.81% |
| `cifar10` | — / 0.95% | — / 0.88% |
| `cifar100` | — / 7.68% | — / 7.56% |

## Bảng 2: ImageNet-1K From Scratch (Tham chiếu trực tiếp Paper Table 2)

| Model | Epochs | SAM Top-1 Err | No-SAM Top-1 Err |
| :--- | :---: | :---: | :---: |
| ResNet-50 | 100 / 200 / 400 | 22.5% / 21.4% / 20.9% | 22.9% / 22.3% / 22.3% |
| ResNet-101 | 100 / 200 / 400 | 20.2% / 19.4% / 19.0% | 21.2% / 20.9% / 22.3% |
| ResNet-152 | 100 / 200 / 400 | 19.2% / 18.5% / 18.4% | 20.4% / 20.3% / 20.9% |

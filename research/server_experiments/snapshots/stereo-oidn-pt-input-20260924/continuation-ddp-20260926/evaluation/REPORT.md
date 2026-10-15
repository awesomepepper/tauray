# PT-input kitchen test

Full-frame, two seeds per SPP and sixteen poses. Mean per-eye metrics.

Official-weight means independent-eye official UNet/TZA with shared noisy-only exposure, not native OIDN RT API.

## Overall

| Model | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |
|---|---:|---:|---:|
| noisy | 0.324851 | 12.8114 | 0.061411 |
| official-weight | 0.131477 | 35.2204 | 0.964164 |
| pa-pt | 0.179167 | 32.1979 | 0.939706 |
| mono-ft-pt | 0.128837 | 35.0475 | 0.965163 |

## 1 SPP

| Model | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |
|---|---:|---:|---:|
| noisy | 0.577830 | 9.2462 | 0.026218 |
| official-weight | 0.161311 | 33.1061 | 0.956777 |
| pa-pt | 0.244065 | 27.7085 | 0.909103 |
| mono-ft-pt | 0.174067 | 31.6474 | 0.956160 |

## 2 SPP

| Model | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |
|---|---:|---:|---:|
| noisy | 0.408663 | 10.4055 | 0.035143 |
| official-weight | 0.145690 | 34.1402 | 0.960468 |
| pa-pt | 0.205473 | 30.3765 | 0.929603 |
| mono-ft-pt | 0.142420 | 33.7479 | 0.961687 |

## 4 SPP

| Model | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |
|---|---:|---:|---:|
| noisy | 0.288969 | 12.2477 | 0.050518 |
| official-weight | 0.130549 | 35.2087 | 0.964332 |
| pa-pt | 0.169110 | 32.6245 | 0.943778 |
| mono-ft-pt | 0.122121 | 35.3946 | 0.966016 |

## 8 SPP

| Model | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |
|---|---:|---:|---:|
| noisy | 0.204300 | 14.7138 | 0.076863 |
| official-weight | 0.115688 | 36.2740 | 0.968024 |
| pa-pt | 0.144865 | 34.5132 | 0.954409 |
| mono-ft-pt | 0.108108 | 36.6294 | 0.969506 |

## 16 SPP

| Model | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ |
|---|---:|---:|---:|
| noisy | 0.144491 | 17.4437 | 0.118315 |
| official-weight | 0.104145 | 37.3729 | 0.971219 |
| pa-pt | 0.132324 | 35.7666 | 0.961637 |
| mono-ft-pt | 0.097467 | 37.8179 | 0.972444 |

